"""Supervised, single-slot llama-server. No downloads, endpoint discovery or retries of generation."""
from dataclasses import dataclass
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
from queue import Empty, Queue
import secrets
import sys
import threading
from time import monotonic, sleep
from typing import Protocol

from carryform_native import Supervisor
from carryform_slots import SlotStore, identity
import carryform_gguf

BUILD = "b13876-6ea86e841"
RUNTIME = "llama-server/" + BUILD + "/appcontainer-1"
WINDOWS_SHA256 = "8892b86f513674c761655b4c7fc8d68bfecf04a4d6f8c7670e41ec4f71e722ec"
CACHE = {"q8":"q8_0", "q4":"q4_0", "f16":"f16"}
HOST = "127.0.0.1"


@dataclass(frozen=True)
class KernelReadinessReport:
    build: str
    device: str
    gpu_layers: int
    context: int
    kv_type: str
    precision: str


class InferenceBackend(Protocol):
    def probe_hardware(self) -> KernelReadinessReport: ...
    def load(self, verified_weights_path, sha256, settings): ...
    def tokenize(self, messages): ...
    def prime_prefix(self, prefix_id, messages): ...
    def generate(self, messages, schema=None, *, grammar_spec=None, max_tokens=None, temperature=0,
                 seed=42, deterministic_audit=False, speculative_mode="none", on_token=None, cancelled=None): ...
    def save_kv_slot(self, slot_key, path): ...
    def restore_kv_slot(self, slot_key, path): ...
    def close(self): ...


class _GenerationCancelled(RuntimeError):
    pass


class VolatileCache:
    def save_kv_slot(self, slot_key, path):
        raise ValueError("persistent KV is disabled for this release")

    restore_kv_slot = save_kv_slot


def server_files(executable):
    return sorted([f for f in executable.parent.iterdir()
                   if f.suffix.lower() == ".dll" or f == executable], key=lambda f: f.name)


def verify_binary(executable):
    if sys.platform != "win32" or platform.machine().lower() not in ("amd64", "x86_64"):
        raise ValueError("no approved llama-server bundle for this platform")
    if executable.name != "llama-server.exe" or not executable.is_file():
        raise ValueError("set CARRYFORM_LLAMA_SERVER to the approved b13876 Windows CPU executable")
    digest = hashlib.sha256()
    for f in server_files(executable):
        if f.is_symlink() or not f.is_file():
            raise ValueError("invalid server bundle")
        with f.open("rb") as stream:
            sha = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                sha.update(chunk)
            digest.update((sha.hexdigest() + " " + f.name + "\n").encode())
    if digest.hexdigest() != WINDOWS_SHA256:
        raise ValueError("llama-server executable or native dependency mismatch")


def messages_for(instruction, text, history=None, examples=None):
    items = [{"role":"system", "content":instruction}] if instruction else []
    for example in examples or ():
        items.extend([{"role":"user", "content":example["text"]},
                      {"role":"assistant", "content":json.dumps(example["approved"])}])
    items.extend({"role":role, "content":content} for role, content in history or [("user", text)])
    return items


def events(response):
    total = 0
    while True:
        line = response.readline(512 * 1024 + 1)
        if not line:
            return
        total += len(line)
        if total > 8 << 20 or not line.endswith(b"\n"):
            raise RuntimeError("invalid local stream size")
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise RuntimeError("invalid local event")
        if line[5:].strip() == b"[DONE]":
            return
        obj = json.loads(line[5:])
        if not isinstance(obj, dict) or "error" in obj:
            raise RuntimeError("local stream failed")
        yield obj


def interruptible(read, cancelled, abort):
    # Keep callbacks and cancellation checks on the owning Work thread, including during prefill.
    pending = Queue(maxsize=32)
    done = threading.Event()

    def send(value):
        from queue import Full
        while not done.is_set():
            try:
                pending.put(value, timeout=.1)
                return
            except Full:
                pass

    def pump():
        try:
            for frame in read():
                if done.is_set():
                    return
                send(frame)
            send(None)
        except Exception:
            send(False)

    if cancelled and cancelled():
        raise _GenerationCancelled("cancelled")
    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    finished = False
    deadline = monotonic() + 600
    try:
        while monotonic() < deadline:
            if cancelled and cancelled():
                raise _GenerationCancelled("cancelled")
            try:
                frame = pending.get(timeout=.025)
            except Empty:
                continue
            if frame is False:
                raise RuntimeError("local inference stream interrupted")
            if frame is None:
                finished = True
                return
            yield frame
        raise RuntimeError("local inference timed out")
    finally:
        done.set()
        if not finished:
            abort()
        thread.join(1)


class LlamaServerBackend(VolatileCache):
    runtime_version = RUNTIME
    unpinned_weights = False
    device = "cpu"
    gpu_layers = 0

    def __init__(self, path=None, settings=None):
        self.child = None
        self.slots = None
        self.cache_hit = False
        self.current_slot = None
        if path is not None:
            from carryform_cpu import TARGETS
            self.load(path, TARGETS[settings["target"]].sha256, settings)

    def load(self, verified_weights_path, sha256, settings):
        from carryform_cpu import TARGETS, verify, validate_output_limit
        import psutil
        start = monotonic()
        if self.child:
            raise ValueError("close the active release first")
        target = TARGETS[settings["target"]]
        if sha256 != target.sha256 or settings["device"] != "cpu" or settings.get("gpu_layers", 0):
            raise ValueError("selected release or device does not match the pinned CPU backend")
        if settings.get("device_requested","cpu") not in ("cpu","auto"):
            raise ValueError("requested acceleration is unavailable in the approved CPU bundle")
        self.context = settings["context"]
        if (type(self.context) is not int or not 512 <= self.context <= min(131072, target.max_ctx)
                or type(settings["threads"]) is not int or settings["threads"] < 1):
            raise ValueError("invalid context or thread count")
        self.max_output_tokens = settings.get("max_output_tokens", 128)
        validate_output_limit(self.max_output_tokens)
        self.kv_type = settings.get("kv_type", "q8")
        cache = CACHE[self.kv_type]
        self.speculative_mode = settings.get("speculative_mode", "none")
        if self.speculative_mode not in ("none", "ngram-simple"):
            raise ValueError("unsupported speculative mode")
        exe = Path(os.environ.get("CARRYFORM_LLAMA_SERVER",
                                  Path(sys.executable).parent / "server" / "llama-server.exe")).absolute()
        if str(exe).startswith(("//", "\\\\")) or str(verified_weights_path).startswith(("//", "\\\\")):
            raise ValueError("only local files are supported")
        verify_binary(exe)
        path = Path(verified_weights_path).resolve()
        stamp = path.stat()
        verify(path, target)
        header = carryform_gguf.inspect(path, self.context)
        if (header["layers"], header["kv_heads"], header["head_dim"], header["kv_head_sum"], header["value_dim"]) != (
                target.layers, target.kv_heads, target.head_dim, target.kv_head_sum or target.layers * target.kv_heads,
                target.value_dim or target.head_dim):
            raise ValueError("unexpected model geometry")
        self.template = target.template if not header["template_hash"] else None
        if self.template == "embedded":
            raise ValueError("model has no usable embedded chat template")
        self.key = secrets.token_hex(32)
        self.alias = secrets.token_hex(16)
        config = dict(server=str(exe.parent), model=str(path), sha256=sha256, context=self.context,
                      threads=settings["threads"], kv=cache, spec=self.speculative_mode,
                      alias=self.alias, resident=settings.get("resident_mib") or 0,
                      persistent=bool(settings.get("slot_store")))
        self.slots = None
        if config["persistent"]:
            binding = {k:v for k,v in config.items() if k not in ("alias","server","model")}
            self.slots = SlotStore(**settings["slot_store"], binding=[RUNTIME, binding])
        try:
            self.child = Supervisor(config, self.key, 2048 + target.overhead + settings.get("kv_mib", 0))
            self.process = psutil.Process(self.child.pid)
            deadline = monotonic() + 120
            while monotonic() < deadline:
                if self.child.process.poll() is not None:
                    raise RuntimeError("llama-server exited before startup")
                if self._json("/health", wait=True).get("status") == "ok":
                    break
                sleep(.08)
            else:
                raise RuntimeError("local server did not become ready")
            self._json("/props", anonymous=True)
            props = self._json("/props")
            current = path.stat()
            if (props.get("build_info") != BUILD or props.get("model_alias") != self.alias
                    or props.get("total_slots") != 1 or props.get("ui") is not False
                    or props.get("cors_proxy_enabled") is not False or props.get("endpoint_slots") is not config["persistent"]
                    or props.get("default_generation_settings", {}).get("n_ctx") != self.context
                    or props.get("model_path") != "weights.gguf" or not props.get("model_ftype")
                    or (stamp.st_ino, stamp.st_mtime_ns, stamp.st_size) !=
                       (current.st_ino, current.st_mtime_ns, current.st_size)):
                raise RuntimeError("server readiness or release identity mismatch")
            self.report = KernelReadinessReport(BUILD, "cpu", 0, self.context, self.kv_type, props["model_ftype"])
            self.load_ms = round(1000 * (monotonic() - start))
            return self
        except BaseException:
            self.close()
            raise

    def probe_hardware(self):
        if not self.child or self.child.process.poll() is not None:
            raise RuntimeError("pinned inference worker unavailable")
        return self.report

    def _json(self, path, body=None, *, wait=False, anonymous=False):
        try:
            with self.child.request(path, body, anonymous) as response:
                if (wait and response.status == 503) or (anonymous and response.status == 401):
                    return {}
                if anonymous or response.status != 200:
                    raise RuntimeError("local server rejected " + path)
                raw = response.read((4 << 20) + 1)
                if len(raw) <= 4 << 20:
                    obj = json.loads(raw)
                    if isinstance(obj, dict):
                        return obj
                raise RuntimeError("invalid local server reply")
        except (ValueError, HTTPException, OSError):
            raise RuntimeError("local server unavailable or malformed reply") from None

    def _slot(self, key, path, operation):
        if not self.slots or not self.child or path != self.slots.path(key):
            raise ValueError("slot path outside the approved cache")
        stage = self.child.state / "cache.bin"
        try:
            if operation == "restore" and not self.slots.get(key, stage):
                return False
            result = self._json("/slots/0?action=" + operation, {"filename":stage.name})
            if result.get("id_slot") != 0 or not result.get("n_saved" if operation == "save" else "n_restored"):
                raise RuntimeError("invalid KV receipt")
            if operation == "save":
                self.slots.put(key, stage)
            self.current_slot = key
            return True
        finally:
            stage.unlink(missing_ok=True)

    def save_kv_slot(self, slot_key, path):
        if not self.current_slot or self.current_slot != slot_key:
            raise ValueError("slot identity changed")
        return self._slot(slot_key, path, "save")

    def restore_kv_slot(self, slot_key, path):
        return self._slot(slot_key, path, "restore")

    def tokenize(self, messages):
        if self.template:
            from carryform_cpu import _format_messages
            instruction = messages[0]["content"] if messages[0]["role"] == "system" else ""
            turns = [(m["role"], m["content"]) for m in messages if m["role"] != "system"]
            return _format_messages(_Tokenizer(self), self.template, instruction, "", turns)
        prompt = self._json("/apply-template", {"messages":messages}).get("prompt")
        if not isinstance(prompt, str) or not prompt:
            raise RuntimeError("local template did not produce a prompt")
        return _Tokenizer(self).tokenize(prompt.encode(), add_bos=False, special=True)

    def tokens(self, instruction, text, reserve=None, history=None, examples=None):
        ids = self.tokenize(messages_for(instruction, text, history, examples))
        reserve = self.max_output_tokens if reserve is None else reserve
        if len(ids) + reserve > self.context:
            raise ValueError(f"input exceeds the fitted context with {reserve} tokens reserved")
        return ids

    def prime_prefix(self, prefix_id, messages):
        if self.template in ("gemma", "mistral") and messages[-1] == {"role":"user", "content":""}:
            from carryform_cpu import _format_messages
            instruction = messages[0]["content"] if messages[0]["role"] == "system" else ""
            turns = [(m["role"],m["content"]) for m in messages if m["role"] != "system"]
            ids = _format_messages(_Tokenizer(self), self.template, instruction, "", turns, prefix=True)
        else:
            ids = self.tokenize(messages)
        if len(ids) >= self.context:
            raise ValueError("system prompt exceeds the fitted context")
        # This build samples even when n_predict=0. Never issue a hidden completion.
        # Validate the prefix now and allow the sole real generation to populate KV.
        self.prefix_id = identity([prefix_id,ids])

    def prime(self, instruction, examples=None):
        self.prime_prefix("active", messages_for(instruction, "", examples=examples))

    def _stream(self, payload):
        with self.child.request("/completion", payload) as response:
            if response.status != 200:
                raise RuntimeError("local generation rejected")
            yield from events(response)

    def generate(self, messages, schema=None, *, grammar_spec=None, max_tokens=None, temperature=0,
                 seed=42, deterministic_audit=False, speculative_mode="none", on_token=None, cancelled=None):
        start = monotonic()
        mode = "none" if deterministic_audit else speculative_mode
        if self.speculative_mode != mode:
            raise ValueError("speculative mode differs from the installed worker")
        limit = self.max_output_tokens if max_tokens is None else max_tokens
        ids = self.tokenize(messages) if messages and isinstance(messages[0], dict) else messages
        if not ids or limit < 1 or len(ids) + limit > self.context:
            raise ValueError("input exceeds the fitted context")
        payload = dict(prompt=ids, n_predict=limit, temperature=temperature, seed=seed, stream=True,
                       cache_prompt=not deterministic_audit, repeat_penalty=1.0, return_tokens=True)
        spec = grammar_spec if grammar_spec is not None else schema
        if spec is not None:
            payload["grammar" if isinstance(spec, str) else "json_schema"] = spec
        self.cache_hit = False
        key = None
        if self.slots and not deterministic_audit:
            # The server recomputes the nonmatching suffix and samples each request afresh.
            # Keep only the latest slot per explicitly primed task, otherwise bind the exact request.
            key = getattr(self, "prefix_id", None) or identity(payload)
            if self.current_slot != key:
                self.cache_hit = self.restore_kv_slot(key, self.slots.path(key))
            payload["id_slot"] = 0
        self.current_slot = None
        pieces = []
        self.completion_tokens = 0
        stopped = False
        for frame in interruptible(lambda: self._stream(payload), cancelled, self.close):
            piece, count = frame.get("content"), frame.get("tokens_predicted")
            if (stopped or not isinstance(piece, str) or type(count) is not int
                    or not self.completion_tokens <= count <= limit):
                raise RuntimeError("malformed generation")
            self.completion_tokens = count
            if piece:
                pieces.append(piece)
                if on_token:
                    on_token(piece, count)
            if frame.get("stop"):
                if (frame.get("stop_type") not in ("eos", "word") or frame.get("truncated")
                        or frame.get("model") != self.alias):
                    raise RuntimeError("incomplete generation")
                stopped = True
        content = "".join(pieces).strip()
        if not stopped or not content:
            raise RuntimeError("incomplete generation")
        if cancelled and cancelled():
            raise _GenerationCancelled("cancelled")
        if key is not None:
            self.current_slot = key
            self.save_kv_slot(key, self.slots.path(key))
        return content, round(1000 * (monotonic() - start))

    def complete(self, instruction, text, limit, grammar=None, cancelled=None, history=None, *, on_token=None):
        ids = self.tokens(instruction, text, reserve=limit, history=history)
        return self.generate(ids, grammar_spec=grammar, max_tokens=limit, on_token=on_token,
                             cancelled=cancelled, speculative_mode=self.speculative_mode)[0]

    def close(self):
        child, self.child = self.child, None
        self.key = None
        self.current_slot = self.prefix_id = None
        if child:
            child.close()


class _Tokenizer:
    def __init__(self, server):
        self.server = server

    def tokenize(self, text, add_bos=False, special=False):
        result = self.server._json("/tokenize", {"content":text.decode(), "add_special":add_bos,
                                                 "parse_special":special}).get("tokens")
        if not isinstance(result, list) or not all(type(n) is int and n >= 0 for n in result):
            raise RuntimeError("invalid tokenizer reply")
        return result

    def _special(self, key):
        symbol = self.server._json("/props").get(key)
        ids = self.tokenize(symbol.encode(), special=True) if symbol else []
        if len(ids) != 1:
            raise ValueError("required special token unavailable")
        return ids[0]

    def token_bos(self):
        return self._special("bos_token")

    def token_eos(self):
        return self._special("eos_token")
