"""Stdio worker for explicitly provisioned native hosts. No model or endpoint discovery."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys


def require(value):
    if not value:
        raise ValueError("unverified device execution")


def structural_tag(schema):
    return {"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<answer>"],
            "tags":[{"type":"tag","begin":"<answer>","content":{"type":"json_schema","json_schema":schema},
                     "end":"</answer>"}],"at_least_one":True,"stop_after_first":True}}


def final_text(raw):
    prefix, marker, text = raw.partition("<answer>")
    require(marker and text.endswith("</answer>") and "<answer>" not in text)
    extracted = text[:-len("</answer>")]
    json.loads(extracted)
    return extracted


def emit(value):
    channel.write(json.dumps(value,allow_nan=False).encode()+b"\n")
    channel.flush()


def inspect_gpu(model):
    """Run inside the vLLM executor. Report the actual loaded layers, not host CUDA availability."""
    import torch
    parameter = next(model.parameters())
    if parameter.device.type != "cuda":
        raise ValueError("GPU weights unavailable")
    device = "rocm" if torch.version.hip else "cuda"
    props = torch.cuda.get_device_properties(parameter.device)
    kernels = set()
    for layer in model.modules():
        method = getattr(layer,"quant_method",None)
        if method is not None:
            kernels.add(type(method).__name__)
            for field in ("kernel","_kernel","linear_kernel","moe_kernel","backend"):
                value = getattr(method,field,None)
                if value is not None:
                    kernels.add(value.__name__ if isinstance(value,type) else type(value).__name__)
    return dict(device=device,major=props.major,architecture=getattr(props,"gcnArchName",""),
                dtype=str(parameter.dtype).removeprefix("torch."), kernels=sorted(kernels))


def verify_gpu(report, precision, kernel):
    if precision in ("nvfp4","mxfp4"):
        require(kernel in report["kernels"])
        require(not any(any(bad in value.lower() for bad in ("marlin","emulat","w4a16"))
                        for value in report["kernels"]))
        require(any(part in kernel.lower() for part in ("cutlass","flashinfer","flydsl","aiter","triton")))
        require(precision in kernel.lower() or ("fp4" in kernel.lower() and precision=="nvfp4"))
        if report["device"]=="cuda":
            require(report["major"] in (10,12))
        else:
            require(precision=="mxfp4" and report["architecture"].startswith(("gfx950","gfx120")))
    else:
        require(precision==report["dtype"] and kernel=="dense")


def start_mp(policy, scratch):
    """Run inside the same private PID and network namespaces as the engine."""
    import socket
    import subprocess
    import time
    require(os.environ["PYTHONHASHSEED"]=="0" and not sys.flags.hash_randomization)
    require(importlib.metadata.version("lmcache")==policy["version"])
    command = [str(Path(sys.executable).with_name("lmcache")), "server",
               "--host", "127.0.0.1", "--port", "5555", "--http-host", "127.0.0.1",
               "--l1-size-gb", str(policy["ram_gib"]), "--eviction-policy", "LRU", "--disable-observability"]
    if policy["disk_mib"]:
        disk = scratch/"l2"
        disk.mkdir(mode=0o700)
        command.extend(["--l2-adapter", json.dumps(dict(type="fs",base_path=str(disk)))])
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,close_fds=True)
    until = time.monotonic()+90
    while time.monotonic()<until and process.poll() is None:
        try:
            with socket.create_connection(("127.0.0.1",5555),timeout=.25):
                return process
        except OSError:
            time.sleep(.15)
    process.kill()
    process.wait()
    raise RuntimeError("MP server unavailable")


class VLLM:
    def __init__(self, spec, weights, stage, audit, mode):
        from vllm import LLM
        version = importlib.metadata.version("vllm")
        require(version==spec["version"])
        self.reasoning = spec["reasoning"]
        quantized = spec["precision"] in ("nvfp4","mxfp4")
        optional = {}
        self.mp = None
        if not audit and spec.get("lmcache_mp"):
            self.mp = start_mp(spec["lmcache_mp"], Path(stage).parent)
            from vllm.config import KVTransferConfig
            optional["disable_hybrid_kv_cache_manager"] = True
            optional["kv_transfer_config"] = KVTransferConfig(
                kv_connector="LMCacheMPConnector",kv_role="kv_both",
                kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
                kv_connector_extra_config={"lmcache.mp.host":"tcp://127.0.0.1","lmcache.mp.port":5555,
                                           "lmcache.mp.mp_transfer_mode":"engine_driven"})
        if mode=="mtp":
            # Let the runtime resolve only heads from this checkpoint. No second path is permitted.
            optional["speculative_config"] = {"method":"mtp","num_speculative_tokens":2}
        elif mode=="ngram":
            optional["speculative_config"] = {"method":"ngram","num_speculative_tokens":3,
                                              "prompt_lookup_min":2,"prompt_lookup_max":4}
        decoder = "guidance" if spec["decoder"]=="llguidance" else "xgrammar"
        self.model = LLM(model=weights,tokenizer=weights,trust_remote_code=False,load_format="safetensors",
                         tensor_parallel_size=1,distributed_executor_backend="uni",max_num_seqs=1,
                         max_model_len=spec["context"],kv_cache_dtype=spec["kv_type"],
                         dtype="auto" if quantized else spec["precision"],enable_prefix_caching=not audit and self.mp is None,
                         structured_outputs_config={"backend":decoder},**optional)
        self.tokenizer = self.model.get_tokenizer()
        self.runtime = self.model.llm_engine
        config = self.runtime.vllm_config
        require(config.structured_outputs_config.backend==decoder)
        actual, = self.model.apply_model(inspect_gpu)
        require(actual["device"] == spec["device"])
        verify_gpu(actual,spec["precision"],spec["kernel"])
        sc = config.speculative_config
        if sc:
            require(mode!="none" and (sc.method==mode or mode=="mtp" and sc.method.endswith("_mtp")))
            if mode=="mtp":
                require(Path(sc.draft_model_config.model).resolve()==Path(weights).resolve())
        else:
            require(mode=="none")
        if self.mp:
            require(config.kv_transfer_config.kv_connector=="LMCacheMPConnector" and self.mp.poll() is None)
        else:
            require(config.kv_transfer_config is None)
        if audit or self.mp:
            require(not config.cache_config.enable_prefix_caching)
        self.report = dict(version=version,device=actual["device"],precision=spec["precision"],
                           kernel=spec["kernel"],context=config.model_config.max_model_len,
                           kv_type=config.cache_config.cache_dtype,speculative_mode=mode)
        self.index = 0

    def generate(self, ids, constraint, limit, seed, temperature, restored, persist):
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams
        require(not restored and not persist and (not self.mp or self.mp.poll() is None))
        tagged = self.reasoning and isinstance(constraint,dict)
        if tagged:
            structured = StructuredOutputsParams(structural_tag=json.dumps(structural_tag(constraint)))
        elif isinstance(constraint,dict):
            structured = StructuredOutputsParams(json=constraint)
        elif isinstance(constraint,str):
            structured = StructuredOutputsParams(grammar=constraint)
        else:
            structured = None
        options = SamplingParams(n=1,max_tokens=limit,temperature=temperature,seed=seed,structured_outputs=structured)
        self.index += 1
        key = str(self.index)
        self.runtime.add_request(key,{"prompt_token_ids":ids},options)
        previous = ""
        done = False
        try:
            while not done:
                for result in self.runtime.step():
                    require(result.request_id==key)
                    choice, = result.outputs
                    text = choice.text
                    require(text.startswith(previous))
                    if not tagged and len(text)>len(previous):
                        emit(dict(text=text[len(previous):],tokens=len(choice.token_ids)))
                    previous = text
                    if result.finished:
                        require(choice.finish_reason=="stop")
                        if tagged:
                            emit(dict(text=final_text(text),tokens=len(choice.token_ids)))
                        done = True
        finally:
            if not done:
                self.runtime.abort_request([key])
        require(not self.mp or self.mp.poll() is None)
        return "stop"


class Mask:
    """Apply the current XGrammar token bitmask to MLX logits before sampling."""
    def __init__(self, tokenizer, constraint, tagged):
        import xgrammar as xgr
        info = xgr.TokenizerInfo.from_huggingface(tokenizer)
        compiler = xgr.GrammarCompiler(info)
        if tagged:
            grammar = compiler.compile_structural_tag(json.dumps(structural_tag(constraint)))
        elif isinstance(constraint,dict):
            grammar = compiler.compile_json_schema(json.dumps(constraint))
        else:
            grammar = compiler.compile_grammar(constraint)
        self.matcher = xgr.GrammarMatcher(grammar)
        self.first = True

    def __call__(self, tokens, logits):
        import mlx.core as mx
        import xgrammar as xgr
        if not self.first:
            require(self.matcher.accept_token(int(tokens[-1].item())))
        self.first = False
        if self.matcher.is_terminated():
            return logits
        n = logits.shape[-1]
        mask = xgr.allocate_token_bitmask(1,n)
        self.matcher.fill_next_token_bitmask(mask)
        bits = mx.array(mask.numpy().view("uint32").copy())
        i = mx.arange(n,dtype=mx.uint32)
        allowed = ((bits[0,i//32] >> (i%32)) & 1) != 0
        return mx.where(allowed,logits,-mx.inf)


class MLX:
    def __init__(self,spec,weights,stage,audit,mode):
        import mlx.core as mx
        from mlx_lm import load
        version = importlib.metadata.version("mlx-lm")
        require(version==spec["version"] and mode=="none" and mx.is_available(mx.gpu))
        mx.set_default_device(mx.gpu)
        require(mx.default_device()==mx.gpu)
        self.model,wrapper = load(weights,tokenizer_config={"trust_remote_code":False},lazy=False)
        self.tokenizer = getattr(wrapper,"_tokenizer",wrapper)
        self.wrapper = wrapper
        self.stage = stage
        self.cache = None
        self.live = None
        self.reasoning = spec["reasoning"]
        dimensions = json.loads((Path(weights)/"config.json").read_bytes())
        require(spec["context"]<=dimensions["max_position_embeddings"])
        bits = {layer.bits for layer in self.model.modules() if hasattr(layer,"bits")}
        if bits:
            require(len(bits)==1)
            precision = "q"+str(next(iter(bits)))
        else:
            from mlx.utils import tree_flatten
            dtypes = {str(v.dtype).split(".")[-1] for _,v in tree_flatten(self.model.parameters()) if v.ndim>1}
            require(len(dtypes)==1)
            precision = next(iter(dtypes))
        test = mx.array([1])+mx.array([2])
        mx.eval(test)
        require(test.item()==3)
        self.report = dict(version=version,device="metal",kernel="metal",precision=precision,
                           context=spec["context"],kv_type="auto",speculative_mode="none")

    def restore(self):
        from mlx_lm.models.cache import load_prompt_cache
        self.cache = load_prompt_cache(self.stage)
        return True

    def save(self):
        require(Path(self.stage).is_file())
        return True

    def generate(self,ids,constraint,limit,seed,temperature,restored,persist,prefix_size):
        import mlx.core as mx
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.models.cache import make_prompt_cache, save_prompt_cache
        tagged = self.reasoning and isinstance(constraint,dict)
        processors = [Mask(self.tokenizer,constraint,tagged)] if constraint else []
        mx.random.seed(seed)
        cache = self.cache if restored else make_prompt_cache(self.model)
        self.cache = None
        if prefix_size:
            import copy
            require(0 < prefix_size < len(ids))
            prefix = ids[:prefix_size]
            if self.live and self.live[0] == prefix:
                cache = self.live[1]
            elif not restored:
                for start in range(0,prefix_size,512):
                    self.model(mx.array([prefix[start:start+512]]),cache=cache)
                    mx.eval([c.state for c in cache])
            self.live = (prefix,cache)
            if persist:
                save_prompt_cache(self.stage,cache)
            # Generation mutates only a copy of the prefix. Never persist an answer.
            cache = copy.deepcopy(cache)
            ids = ids[prefix_size:]
        raw = ""
        reason = None
        for token in stream_generate(self.model,self.wrapper,prompt=mx.array(ids),max_tokens=limit,
                                     sampler=make_sampler(temp=temperature),prompt_cache=cache,
                                     logits_processors=processors):
            raw += token.text
            reason = token.finish_reason
            if not tagged:
                emit(dict(text=token.text,tokens=token.generation_tokens))
        require(reason=="stop")
        if tagged:
            emit(dict(text=final_text(raw),tokens=token.generation_tokens))
        return "stop"


def run():
    worker = None
    while line := sys.stdin.buffer.readline((8<<20)+1):
        try:
            require(line.endswith(b"\n") and len(line)<=8<<20)
            req = json.loads(line)
            op = req.pop("op")
            if op=="load":
                require(worker is None)
                spec = req["spec"]
                require(importlib.metadata.version(spec["decoder"])==spec["decoder_version"])
                worker = {"mlx":MLX,"vllm":VLLM}[req["spec"]["backend"]](**req)
                reply = worker.report
            elif op=="tokenize":
                messages = req["messages"]
                if worker.reasoning:
                    messages = [dict(m) for m in messages]
                    messages[0]["content"] += "\nFor JSON tasks put only the final JSON inside <answer> and </answer>."
                reply = worker.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                              return_dict=False,enable_thinking=worker.reasoning)
                if isinstance(reply,dict) or hasattr(reply,"input_ids"):
                    reply = reply["input_ids"]
            elif op=="generate":
                reply = worker.generate(**req)
            elif op in ("restore","save") and isinstance(worker,MLX):
                reply = getattr(worker,op)()
            else:
                raise ValueError()
            emit(dict(result=reply))
        except Exception:
            emit(dict(error=True))
            return


if __name__=="__main__":
    os.umask(0o077)
    channel = os.fdopen(os.dup(sys.stdout.fileno()),"wb",buffering=0)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    run()
