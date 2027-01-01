"""Explicit local snapshot releases. Backend selection happens at installation only."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import time

from carryform_child import Child
from carryform_isolation import sandbox
from carryform_server import KernelReadinessReport, messages_for, interruptible
from carryform_slots import SlotStore, identity

BACKENDS = ("mlx", "vllm")
KV = ("auto", "fp8", "turboquant_k8v4", "turboquant_k3v4_nc")
FORM = "carryform.engine/1"


def require(ok, message="invalid pinned engine manifest"):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for part in iter(lambda:source.read(1<<20), b""):
            h.update(part)
    return h.hexdigest()


def profile(path, backend, verify=True):
    require(backend in BACKENDS and path and not str(path).startswith(("//","\\\\")))
    path = Path(path)
    require(not path.is_symlink() and path.is_file() and path.stat().st_size <= 4 << 20)
    raw = path.read_bytes()
    spec = json.loads(raw)
    fields = {"format","backend","device","version","precision","kernel","kv_type","context","files",
              "speculative_mode","reasoning","decoder","decoder_version"}
    require(isinstance(spec,dict) and fields <= set(spec) <= fields | {"comparison_sha256","lmcache_mp"})
    require(spec["format"] == FORM and spec["backend"] == backend and type(spec["reasoning"]) is bool)
    require(type(spec["context"]) is int and 512 <= spec["context"] <= 131072)
    for name in ("version","precision","kernel"):
        require(isinstance(spec[name],str) and re.fullmatch(r"[\w.+-]{1,120}",spec[name]))
    require(spec["decoder"]=="xgrammar" or backend=="vllm" and spec["decoder"]=="llguidance" and not spec["reasoning"],
            "select XGrammar for structural tags or MLX")
    require(isinstance(spec["decoder_version"],str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}",spec["decoder_version"]))
    if backend == "mlx":
        require(spec["device"]=="metal" and spec["kv_type"]=="auto" and spec["kernel"]=="metal"
                and spec["precision"] in ("float16","bfloat16","q4","q8") and spec["speculative_mode"]=="none")
    else:
        require(spec["device"] in ("cuda","rocm") and spec["kv_type"] in KV
                and spec["precision"] in ("float16","bfloat16","nvfp4","mxfp4")
                and spec["speculative_mode"] in ("none","mtp","ngram"))
        if spec["precision"]=="nvfp4":
            require(spec["device"]=="cuda")
    if "lmcache_mp" in spec:
        mp = spec["lmcache_mp"]
        require(backend=="vllm" and spec["device"]=="cuda" and spec["speculative_mode"]=="none"
                and type(mp) is dict and set(mp)=={"version","ram_gib","disk_mib","canaries"}
                and isinstance(mp["version"],str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,3}",mp["version"])
                and type(mp["ram_gib"]) is int and 1 <= mp["ram_gib"] <= 256
                and type(mp["disk_mib"]) is int and 0 <= mp["disk_mib"] <= 16384
                and type(mp["canaries"]) is dict and 0 < len(mp["canaries"]) <= 4096
                and all(isinstance(v,str) and re.fullmatch("[0-9a-f]{64}",v)
                        for pair in mp["canaries"].items() for v in pair), "invalid MP canary release")
    files = spec["files"]
    require(type(files) is dict and "config.json" in files and "tokenizer_config.json" in files
            and any(n.endswith(".safetensors") for n in files))
    weights = path.resolve().parent / "weights"
    require(not weights.is_symlink() and weights.is_dir())
    require(set(files) == {item.name for item in weights.iterdir()})
    total = 0
    for name, sha in files.items():
        f = weights / name
        require(re.fullmatch(r"[A-Za-z0-9_.-]+\.(safetensors|json|txt|jinja|model|tiktoken)",name)
                and f.is_file() and not f.is_symlink() and f.resolve().parent == weights
                and type(sha) is str and re.fullmatch("[a-f0-9]{64}",sha))
        total += f.stat().st_size
        if verify:
            require(digest(f)==sha,"model package changed")
    if spec["kv_type"].startswith("turboquant"):
        paired = path.parent / "comparison.json"
        require(not paired.is_symlink() and paired.is_file() and paired.stat().st_size <= 16 << 20
                and digest(paired)==spec.get("comparison_sha256"),"require a pinned local KV comparison")
        evidence = json.loads(paired.read_bytes())
        from carryform_diff import compare
        require(evidence.get("baseline_kv") in ("fp8","float16") and evidence.get("candidate_kv")==spec["kv_type"]
                and evidence.get("weights")==identity(files) and evidence.get("approved") and
                evidence.get("reviewer") and evidence.get("accepted") is True,"missing reviewed KV evidence")
        require(all(type(evidence.get(name)) is dict and evidence[name] and
                    all(type(row) is dict and row for row in evidence[name].values())
                    for name in ("approved","baseline","candidate")), "empty or invalid KV comparison")
        diff = compare(evidence["approved"],evidence["baseline"],evidence["candidate"])
        require(diff["counts"]["lost"]==diff["counts"]["missed"]==0 and diff["counts"]["kept"]>0,
                "KV comparison did not preserve required fields")
    elif "comparison_sha256" in spec:
        raise ValueError("unexpected KV evidence")
    return dict(backend=backend, target=backend, runtime=f"{backend}/{spec['version']}/1",
                sha256=hashlib.sha256(raw).hexdigest(),context=spec["context"],threads=1,device=spec["device"],
                kv_type=spec["kv_type"],gpu_layers=-1,weights_mib=(total+1048575)//1048576,
                max_output_tokens=128,spec=spec, fits=True)


class LocalAccelerator:
    unpinned_weights = False
    gpu_layers = -1

    def __init__(self, path=None, settings=None):
        self.child = self.tmp = self.slots = None
        self.current_slot = None
        self.prefix = []
        self.cache_hit = False
        if path is not None:
            self.load(path, settings["sha256"], settings)

    def load(self, verified_weights_path, sha256, settings):
        start = time.monotonic()
        require(not self.child,"close the active release before loading")
        path = Path(verified_weights_path).resolve(strict=True)
        spec = profile(path, self.backend)
        require(spec["sha256"]==sha256 and all(settings[k]==spec[k] for k in ("runtime","device","context","kv_type")),
                "installation and accelerator pins differ")
        if self.backend=="mlx":
            require(sys.platform=="darwin" and platform.machine()=="arm64","MLX requires Apple Silicon")
        else:
            require(sys.platform=="linux","vLLM requires the approved Linux worker")
        actual = spec["spec"]
        self.slots = None
        self.current_slot = None
        self.prefix = []
        self.audit = settings.get("deterministic_audit",False)
        self.mp = None if self.audit else actual.get("lmcache_mp")
        self.release_key = identity({k:v for k,v in actual.items() if k!="lmcache_mp"})
        self.speculative_mode = "none" if self.audit else actual["speculative_mode"]
        self.runtime_version, self.device = spec["runtime"],spec["device"]
        self.context, self.kv_type = spec["context"],spec["kv_type"]
        self.max_output_tokens = settings.get("max_output_tokens",128)
        require(16 <= self.max_output_tokens <= min(4096,self.context-1))
        if settings.get("slot_store") and not self.audit:
            require(self.backend=="mlx","disk slots require a managed MLX or GGUF release")
            self.slots = SlotStore(**settings["slot_store"],binding=[sha256,self.runtime_version])
        self.tmp = tempfile.TemporaryDirectory(prefix="carryform-")
        scratch = Path(self.tmp.name).resolve()
        self.stage = scratch/"prompt.safetensors"
        weights = path.parent/"weights"
        worker = Path(__file__).with_name("carryform_device.py").resolve()
        try:
            argv = sandbox([sys.executable,"-s","-P","-B","-u",worker],reads=[weights],scratch=scratch,device=self.device)
            env = dict(PATH="/usr/bin:/bin",PYTHONHASHSEED="0",LMCACHE_TRACK_USAGE="false",HOME=str(scratch),TMPDIR=str(scratch),HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1",VLLM_NO_USAGE_STATS="1",DO_NOT_TRACK="1",VLLM_WORKER_MULTIPROC_METHOD="spawn",
                       VLLM_HOST_IP="127.0.0.1",CUDA_VISIBLE_DEVICES="0",ROCR_VISIBLE_DEVICES="0")
            self.child = Child(argv, cwd=scratch,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
            import psutil
            self.process = psutil.Process(self.child.process.pid)
            self.peak_rss = 0
            report = self._call("load",spec=actual,weights=str(weights),stage=str(self.stage),
                                audit=self.audit,mode=self.speculative_mode)
            self._check(report,actual)
            self.report = KernelReadinessReport(self.runtime_version,self.device,-1,self.context,
                                                self.kv_type,actual["precision"])
            self.load_ms = round(1000*(time.monotonic()-start))
            return self
        except BaseException:
            self.close()
            raise

    def _check(self, report, spec):
        for k in ("version","precision","kernel","device","kv_type","context"):
            require(report.get(k)==spec[k],f"accelerator disagrees on {k}")
        require(report.get("speculative_mode")==self.speculative_mode,"decoding mode mismatch")

    def probe_hardware(self):
        require(self.child and self.child.process.poll() is None,"accelerator unavailable")
        return self.report

    def _sample_rss(self):
        # bwrap itself owns no weights. Sample the whole isolated tree at
        # completed operation boundaries, including vLLM subprocesses.
        import psutil
        try:
            children = self.process.children(recursive=True)
            rss = self.process.memory_info().rss
            active = 0
            for child in children:
                try:
                    rss += child.memory_info().rss
                    active += 1
                except psutil.NoSuchProcess:
                    continue  # short-lived helpers may have exited
        except psutil.Error as exc:
            raise RuntimeError("cannot measure isolated worker memory") from exc
        if self.backend == "vllm" and not active:
            raise RuntimeError("missing sandboxed model worker")
        self.peak_rss = max(self.peak_rss, rss)

    def _exchange(self, op, **params):
        proc = self.child.process
        msg = json.dumps(dict(op=op,**params),allow_nan=False).encode()
        require(len(msg)<=8<<20,"request too large")
        proc.stdin.write(msg+b"\n")
        proc.stdin.flush()
        while True:
            data = proc.stdout.readline((8<<20)+1)
            if not data.endswith(b"\n") or len(data)>8<<20:
                raise RuntimeError("isolated accelerator disconnected")
            frame = json.loads(data)
            if "error" in frame:
                raise RuntimeError("isolated accelerator rejected "+op)
            if "result" in frame:
                self._sample_rss()
                yield frame
                return
            yield frame

    def _call(self, op, **params):
        import threading
        timer = threading.Timer(300 if op=="load" else 60, self.child.process.kill)
        timer.daemon = True
        timer.start()
        try:
            frame, = self._exchange(op,**params)
            return frame["result"]
        finally:
            timer.cancel()

    def tokenize(self, messages):
        ids = self._call("tokenize",messages=messages)
        require(type(ids) is list and ids and all(type(n) is int and n>=0 for n in ids),"invalid tokens")
        return ids

    def tokens(self,instruction,text,reserve=None,history=None,examples=None):
        ids = self.tokenize(messages_for(instruction,text,history,examples))
        require(len(ids)+(reserve or self.max_output_tokens)<=self.context,"input exceeds release context")
        return ids

    def prime_prefix(self,prefix_id,messages):
        self.prefix = self.tokenize(messages)
        require(len(self.prefix)<self.context,"prefix exceeds context")
        self.prefix_id = prefix_id

    def prime(self,instruction,examples=None):
        self.prime_prefix("active",messages_for(instruction,"",examples=examples))

    def save_kv_slot(self,slot_key,path):
        require(self.slots and self.current_slot==slot_key and self.slots.path(slot_key)==path,"invalid slot")
        try:
            self._call("save")
            self.slots.put(slot_key,self.stage)
        finally:
            self.stage.unlink(missing_ok=True)

    def restore_kv_slot(self,slot_key,path):
        require(self.slots and self.slots.path(slot_key)==path,"invalid slot")
        try:
            if not self.slots.get(slot_key,self.stage):
                return False
            self._call("restore")
            return True
        finally:
            self.stage.unlink(missing_ok=True)

    def _collect_mp(self):
        # The host owns the disposable L2 directory. Never follow links supplied by a worker.
        if not self.mp or not self.mp["disk_mib"]:
            return
        root = self.stage.parent / "l2"
        require(not root.is_symlink() and root.is_dir(), "missing isolated MP storage")
        files = []
        for folder, dirs, names in os.walk(root, followlinks=False):
            for name in dirs + names:
                path = Path(folder)/name
                require(not path.is_symlink() and path.resolve().is_relative_to(root), "invalid MP storage")
                if name in names:
                    try:
                        stat = path.stat()
                    except FileNotFoundError:
                        continue
                    require(path.is_file() and stat.st_nlink==1, "invalid MP entry")
                    files.append((stat.st_mtime_ns, path, stat.st_size))
        size = sum(row[2] for row in files)
        for _,path,length in sorted(files):
            if size <= self.mp["disk_mib"] << 20:
                break
            path.unlink(missing_ok=True)
            size -= length

    def generate(self,messages,schema=None,*,grammar_spec=None,max_tokens=None,temperature=0,seed=42,
                 deterministic_audit=False,speculative_mode="none",on_token=None,cancelled=None):
        start = time.monotonic()
        require(self.audit==deterministic_audit and self.speculative_mode==("none" if self.audit else speculative_mode),
                "requested decoding does not match the installed worker")
        ids = self.tokenize(messages) if messages and isinstance(messages[0],dict) else messages
        limit = self.max_output_tokens if max_tokens is None else max_tokens
        require(ids and 0<limit<=4096 and len(ids)+limit<=self.context,"input exceeds release context")
        constraint = grammar_spec if grammar_spec is not None else schema
        key = identity([self.release_key,ids,constraint,seed,float(temperature),limit])
        if self.mp:
            require(temperature==0 and key in self.mp["canaries"], "MP requires a full-recompute baseline for this input")
            self._collect_mp()
        prefix_size = 0
        if self.backend=="mlx" and not self.audit:
            for a,b in zip(ids[:-1],self.prefix):
                if a!=b:
                    break
                prefix_size += 1
            prefix_size = prefix_size or len(ids)-1
            key = identity([getattr(self,"prefix_id",None), ids[:prefix_size]])
        self.cache_hit = bool(self.slots and self.restore_kv_slot(key,self.slots.path(key)))
        parts = []
        self.completion_tokens = 0
        complete = False
        def read():
            prefix = dict(prefix_size=prefix_size) if self.backend=="mlx" else {}
            yield from self._exchange("generate",ids=ids,constraint=constraint,limit=limit,**prefix,
                                      seed=seed,temperature=temperature,restored=self.cache_hit,persist=bool(self.slots))
        for frame in interruptible(read,cancelled,self.close):
            if "result" in frame:
                complete = frame["result"]=="stop"
                continue
            n = frame["tokens"]
            require(type(n) is int and self.completion_tokens<=n<=limit and type(frame["text"]) is str,
                    "malformed generation")
            self.completion_tokens = n
            parts.append(frame["text"])
            if on_token and not self.mp:
                on_token(frame["text"],n)
        answer = "".join(parts).strip()
        if not complete or not answer:
            raise RuntimeError("incomplete generation")
        self.receipt = {key:identity(answer)}
        if self.mp:
            self._collect_mp()
            if self.mp["canaries"][key] != self.receipt[key]:
                self.close()
                raise RuntimeError("MP result differs from full recomputation")
            if on_token:
                on_token(answer,self.completion_tokens)
        if self.slots:
            self.current_slot = key
            self.save_kv_slot(key,self.slots.path(key))
        return answer,round(1000*(time.monotonic()-start))

    def complete(self,instruction,text,limit,grammar=None,cancelled=None,history=None,*,on_token=None):
        return self.generate(self.tokens(instruction,text,limit,history),grammar_spec=grammar,max_tokens=limit,
                             on_token=on_token,cancelled=cancelled,speculative_mode=self.speculative_mode)[0]

    def close(self):
        if self.child:
            self.child.close()
            self.child = None
        if self.tmp:
            self.tmp.cleanup()
            self.tmp = None


class MlxOmlxBackend(LocalAccelerator):
    backend = "mlx"


class VllmBackend(LocalAccelerator):
    backend = "vllm"


def engine(path, settings):
    return {"mlx":MlxOmlxBackend,"vllm":VllmBackend}[settings["backend"]](path,settings)
