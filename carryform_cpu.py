"""One pinned local target per installation, with optional hardware offload and quantized KV cache.

Only fetch() downloads model files. OpenAICompatEngine connects strictly to loopback (127.0.0.1/localhost).
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from urllib.parse import urlparse


MIB = 1 << 20
REVISION = "62f8c199538474c3e33ed5d7e0580abd66686a27"
REPO = "allenai/OLMo-2-0425-1B-Instruct-GGUF"
RUNTIME = "0.3.19"
OUTPUT_TOKENS = 128
DEVICES = ("auto", "cpu", "metal", "cuda")
KV_TYPES = ("q8", "f16", "q4")
BACKENDS = ("llama-cpp", "openai-compat")
KV_BYTES = {"f16": 2.0, "q8": 1.0, "q4": 0.5}
_LOOPBACK_HOSTS = frozenset(("127.0.0.1", "localhost", "::1"))


@dataclass(frozen=True)
class Target:
    quant: str
    size: int
    sha256: str
    repo: str = REPO
    revision: str = REVISION
    stem: str = "OLMo-2-0425-1B-Instruct"
    kv_heads: int = 16
    layers: int = 16
    head_dim: int = 128
    overhead: int = 640
    template: str = "olmo"
    developer: str = "Ai2"
    origin: str = "US"
    license: str = "Apache-2.0"
    family: str = "olmo2"
    verified_hash: bool = True
    filename: str = ""

    @property
    def url(self):
        name = self.filename or f"{self.stem}-{self.quant}.gguf"
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{name}"


# Keep US-developed Ai2 OLMo 2 as the default and preserve the verified targets first.
# Additional family templates without locally downloaded SHA-256 verification are explicitly
# marked verified_hash=False and unavailable for fetch/fit until pinned.
TARGETS = {
    "olmo2-1b-q4": Target(
        "Q4_K_M", 935515296,
        "abd8187934a438fbf7cfff0a1de5b9d2793ce913f158794df1951dcba6c93cc6",
        developer="Ai2", origin="US", license="Apache-2.0", family="olmo2",
    ),
    "olmo2-1b-q8": Target(
        "Q8_0", 1581667488,
        "4a180742923d27d2434e53062b21f508257a5ee15abda398a3db13385e33d6e6",
        developer="Ai2", origin="US", license="Apache-2.0", family="olmo2",
    ),
    "olmo2-7b-q4": Target(
        "Q4_K_M", 4472020256,
        "e08112e5f84aab7c05fa6e713c58e5214cd5d8e32ed773ff3354b006eed41b95",
        repo="allenai/OLMo-2-1124-7B-Instruct-GGUF",
        revision="caedbd2dcb1a9aa5ee9450a091c5db5632aebccb",
        stem="olmo-2-1124-7B-instruct", kv_heads=32, layers=32, overhead=1536,
        developer="Ai2", origin="US", license="Apache-2.0", family="olmo2",
    ),
    "granite33-2b-q4": Target(
        "Q4_K_M", 1545303328,
        "ac71e9e32c0bea919b409c5918f69ca74339854b0319c5065e4e9fb6d95c4852",
        repo="ibm-granite/granite-3.3-2b-instruct-GGUF",
        revision="7cdf86ccd1f1bb3491c9b7017b033f2e51367397",
        stem="granite-3.3-2b-instruct", kv_heads=8, layers=40, head_dim=64,
        overhead=1280, template="granite",
        developer="IBM", origin="US", license="Apache-2.0", family="granite3",
    ),
    "llama32-3b-q4": Target(
        "Q4_K_M", 2019377696, "",
        repo="bartowski/Llama-3.2-3B-Instruct-GGUF", revision="unverified",
        stem="Llama-3.2-3B-Instruct", kv_heads=8, layers=28, head_dim=128,
        overhead=1024, template="llama3",
        developer="Meta", origin="US", license="Llama-3.2", family="llama3",
        verified_hash=False,
    ),
    "llama31-8b-q4": Target(
        "Q4_K_M", 4920739232, "",
        repo="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", revision="unverified",
        stem="Meta-Llama-3.1-8B-Instruct", kv_heads=8, layers=32, head_dim=128,
        overhead=1536, template="llama3",
        developer="Meta", origin="US", license="Llama-3.1", family="llama3",
        verified_hash=False,
    ),
    "gemma3-4b-q4": Target(
        "Q4_K_M", 2489894016, "",
        repo="bartowski/google_gemma-3-4b-it-GGUF", revision="unverified",
        stem="google_gemma-3-4b-it", kv_heads=4, layers=34, head_dim=256,
        overhead=1280, template="gemma",
        developer="Google", origin="US", license="Gemma", family="gemma3",
        verified_hash=False,
    ),
    "mistral-7b-q4": Target(
        "Q4_K_M", 4368439584, "",
        repo="bartowski/Mistral-7B-Instruct-v0.3-GGUF", revision="unverified",
        stem="Mistral-7B-Instruct-v0.3", kv_heads=8, layers=32, head_dim=128,
        overhead=1536, template="mistral",
        developer="Mistral AI", origin="EU", license="Apache-2.0", family="mistral",
        verified_hash=False,
    ),
    "qwen25-3b-q4": Target(
        "Q4_K_M", 1929903264, "",
        repo="Qwen/Qwen2.5-3B-Instruct-GGUF", revision="unverified",
        stem="qwen2.5-3b-instruct", kv_heads=2, layers=36, head_dim=128,
        overhead=1024, template="chatml",
        developer="Alibaba", origin="CN", license="Qwen", family="qwen25",
        verified_hash=False,
    ),
    "qwen25-7b-q4": Target(
        "Q4_K_M", 4683075232, "",
        repo="Qwen/Qwen2.5-7B-Instruct-GGUF", revision="unverified",
        stem="qwen2.5-7b-instruct", kv_heads=4, layers=28, head_dim=128,
        overhead=1536, template="chatml",
        developer="Alibaba", origin="CN", license="Apache-2.0", family="qwen25",
        verified_hash=False,
    ),
    "qwen25-14b-q4": Target(
        "Q4_K_M", 8988124064, "",
        repo="Qwen/Qwen2.5-14B-Instruct-GGUF", revision="unverified",
        stem="qwen2.5-14b-instruct", kv_heads=8, layers=48, head_dim=128,
        overhead=2048, template="chatml",
        developer="Alibaba", origin="CN", license="Apache-2.0", family="qwen25",
        verified_hash=False,
    ),
}


def runtime_compatible(version_str):
    return version_str == RUNTIME


def validate_output_limit(limit):
    if not (isinstance(limit, int) and 16 <= limit <= 4096):
        raise ValueError("max_output_tokens must be between 16 and 4096")


def detect_device():
    """Detect local hardware acceleration without making network calls."""
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64"):
        return {"device": "metal", "vram_mib": None, "accelerator": "Apple Silicon Metal"}
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
                timeout=4, text=True, stderr=subprocess.DEVNULL,
            )
            first = next((line.strip() for line in out.splitlines() if line.strip()), "")
            if first and "," in first:
                name, free = [part.strip() for part in first.split(",", 1)]
                return {"device": "cuda", "vram_mib": int(free), "accelerator": name}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return {"device": "cpu", "vram_mib": 0, "accelerator": None}


def resolve_device(requested="auto", target=None, gpu_layers=None):
    if requested not in DEVICES:
        raise ValueError(f"unsupported device {requested!r}, choose from {', '.join(DEVICES)}")
    if gpu_layers is not None and (type(gpu_layers) is not int or gpu_layers < -1):
        raise ValueError("gpu_layers must be -1 (all) or a non-negative integer")
    detected = detect_device()
    if requested == "auto":
        chosen = detected["device"]
    elif requested == "cpu":
        chosen = "cpu"
    else:
        if detected["device"] != requested:
            raise ValueError(f"requested device {requested} is unavailable on this host")
        chosen = requested
    if chosen == "cpu" or gpu_layers == 0:
        return "cpu", 0, detected.get("accelerator")
    if gpu_layers is not None:
        return chosen, gpu_layers, detected.get("accelerator")
    if chosen == "metal":
        return "metal", -1, detected.get("accelerator")
    vram = detected.get("vram_mib") or 0
    if target is not None and vram > 0:
        weights_mib = (target.size + MIB - 1) // MIB
        if vram >= weights_mib + 768:
            return chosen, -1, detected.get("accelerator")
        usable_vram = max(0, vram - 512)
        ratio = min(1.0, usable_vram / max(1, weights_mib))
        layers = max(1, int(target.layers * ratio)) if ratio >= 0.15 else 0
        return (chosen if layers else "cpu"), layers, detected.get("accelerator")
    return chosen, -1, detected.get("accelerator")


def sha256_file(path):
    if hasattr(hashlib, "file_digest"):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path, target):
    if not target.verified_hash or not target.sha256:
        raise ValueError("target hash is unverified and unavailable for pinned local execution")
    if not path.is_file():
        raise ValueError("local GGUF missing, restore the selected file")
    if path.stat().st_size != target.size:
        raise ValueError("wrong GGUF size for this target")
    if sha256_file(path) != target.sha256:
        raise ValueError("wrong GGUF SHA-256 for this target")


def fetch(key, path):
    from http.client import HTTPException
    from urllib.request import urlopen

    target = TARGETS[key]
    if not target.verified_hash or not target.sha256:
        raise ValueError(
            f"{key} has no locally verified SHA-256 pin yet; use a verified target or --backend openai-compat"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, target)
        return {"target": key, "status": "already verified"}
    part = path.with_name(path.name + ".part")
    out = part.open("xb")
    try:
        with out:
            with urlopen(target.url, timeout=120) as source:
                while chunk := source.read(MIB):
                    if out.tell() + len(chunk) > target.size:
                        raise ValueError("download exceeds pinned size")
                    out.write(chunk)
                    if out.tell() % (64 * MIB) == 0:
                        print(f"{out.tell() // MIB} MiB received", file=sys.stderr)
        verify(part, target)
        # Windows rename refuses to overwrite. POSIX rename could replace an existing file.
        if os.name == "nt":
            part.rename(path)
        else:
            os.link(part, path)
    except HTTPException as exc:
        raise OSError("incomplete download") from exc
    finally:
        part.unlink(missing_ok=True)
    return {"target": key, "status": "downloaded and verified", "sha256": target.sha256}


def host():
    try:
        import psutil
    except ImportError as exc:
        raise ValueError("install the local extra for host detection and inference") from exc
    return psutil.virtual_memory().available // MIB, psutil.cpu_count(logical=False) or 1


def plan(key, available, cores, budget=None, context=None, threads=None, *,
         device="auto", gpu_layers=None, kv_type="f16", max_output_tokens=OUTPUT_TOKENS):
    # Quantized KV cache (q8 = 50% KV RAM, q4 = 25% KV RAM vs f16).
    # Reserve space for the OS separately from an estimated runtime allowance.
    if budget is not None and budget <= 0:
        raise ValueError("memory budget must be positive")
    if threads is not None and not 1 <= threads <= cores:
        raise ValueError(f"select between 1 and {cores} CPU threads")
    if kv_type not in KV_TYPES:
        raise ValueError(f"unsupported kv_type {kv_type!r}, choose from {', '.join(KV_TYPES)}")
    validate_output_limit(max_output_tokens)
    usable = max(0, available - 1024)
    if budget is not None:
        usable = min(usable, budget)
    target = TARGETS[key]
    chosen_device, chosen_layers, accelerator = resolve_device(device, target, gpu_layers)
    if device in ("cuda", "metal") and not chosen_layers:
        raise ValueError(f"requested device {device} requires GPU offload")
    weights = (target.size + MIB - 1) // MIB
    # With mmap + quantized KV + flash attention, working-set overhead is leaner on q8/q4.
    allowance = target.overhead if kv_type == "f16" else max(448, int(target.overhead * 0.85))
    options = (4096, 2048, 1024, 512)
    if context is not None and context not in options:
        raise ValueError("unsupported context")
    bytes_per_val = KV_BYTES[kv_type]
    for tokens in options if context is None else [context]:
        cache = int(tokens * 2 * target.layers * target.kv_heads * target.head_dim * bytes_per_val) // MIB
        estimate = weights + cache + allowance
        if estimate <= usable:
            break
    fits = target.verified_hash and (estimate <= usable)
    status = "unverified_hash" if not target.verified_hash else ("fits" if fits else "insufficient_ram")
    default_threads = min(6, cores) if chosen_device == "cpu" else min(4, cores)
    return dict(
        target=key,
        developer=target.developer,
        origin=target.origin,
        license=target.license,
        family=target.family,
        verified_hash=target.verified_hash,
        status=status,
        available_mib=available,
        usable_mib=usable,
        weights_mib=weights,
        kv_mib=cache,
        kv_type=kv_type,
        runtime_allowance_mib=allowance,
        estimated_mib=estimate,
        context=tokens,
        threads=threads or default_threads,
        device=chosen_device,
        gpu_layers=chosen_layers,
        accelerator=accelerator,
        max_output_tokens=max_output_tokens,
        fits=fits,
    )


def peak_mib():
    if sys.platform == "win32":
        import psutil
        return round(psutil.Process().memory_info().peak_wset / MIB, 1)
    import resource
    scale = MIB if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)


def _format_messages(model, template, instruction, text, history=None):
    """Build chat-formatted token IDs for single-turn or multi-turn prompts."""
    turns = list(history) if history else [("user", text)]
    if template == "granite":
        tokens = []
        seq = [("system", instruction), *turns, ("assistant", None)]
        for role, content in seq:
            marker = f"<|start_of_role|>{role}<|end_of_role|>"
            tokens.extend(model.tokenize(marker.encode("utf-8"), add_bos=False, special=True))
            if content is not None:
                tokens.extend(model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
                tokens.extend(model.tokenize(b"<|end_of_text|>\n", add_bos=False, special=True))
        return tokens
    if template == "chatml":
        tokens = []
        for role, content in [("system", instruction), *turns]:
            tokens.extend(model.tokenize(f"<|im_start|>{role}\n".encode("utf-8"), add_bos=False, special=True))
            tokens.extend(model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
            tokens.extend(model.tokenize(b"<|im_end|>\n", add_bos=False, special=True))
        tokens.extend(model.tokenize(b"<|im_start|>assistant\n", add_bos=False, special=True))
        return tokens
    if template == "llama3":
        tokens = [model.token_bos()]
        for role, content in [("system", instruction), *turns]:
            tokens.extend(model.tokenize(
                f"<|start_header_id|>{role}<|end_header_id|>\n\n".encode("utf-8"), add_bos=False, special=True))
            tokens.extend(model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
            tokens.extend(model.tokenize(b"<|eot_id|>", add_bos=False, special=True))
        tokens.extend(model.tokenize(b"<|start_header_id|>assistant<|end_header_id|>\n\n", add_bos=False, special=True))
        return tokens
    if template == "gemma":
        tokens = [model.token_bos()]
        first = True
        for role, content in turns:
            grole = "model" if role == "assistant" else "user"
            body = f"{instruction}\n\n{content}" if first and instruction and grole == "user" else content
            first = False
            tokens.extend(model.tokenize(f"<start_of_turn>{grole}\n".encode("utf-8"), add_bos=False, special=True))
            tokens.extend(model.tokenize(body.encode("utf-8"), add_bos=False, special=False))
            tokens.extend(model.tokenize(b"<end_of_turn>\n", add_bos=False, special=True))
        tokens.extend(model.tokenize(b"<start_of_turn>model\n", add_bos=False, special=True))
        return tokens
    if template == "mistral":
        tokens = [model.token_bos()]
        first = True
        for role, content in turns:
            if role == "user":
                body = f"{instruction}\n\n{content}" if first and instruction else content
                first = False
                tokens.extend(model.tokenize(b"[INST] ", add_bos=False, special=True))
                tokens.extend(model.tokenize(body.encode("utf-8"), add_bos=False, special=False))
                tokens.extend(model.tokenize(b" [/INST]", add_bos=False, special=True))
            else:
                tokens.extend(model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
                tokens.append(model.token_eos())
        return tokens
    # Default: olmo template
    parts = [f"<|system|>\n{instruction}"]
    for role, content in turns:
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    prompt = "\n".join(parts)
    tokens = [model.token_eos()]
    tokens.extend(model.tokenize(prompt.encode("utf-8"), add_bos=False, special=False))
    return tokens


class _GenerationCancelled(RuntimeError):
    """Cancellation is distinct from a normal end token and a decoding failure."""


class Engine:
    def __init__(self, path, settings):
        try:
            import llama_cpp
        except (ImportError, OSError) as exc:
            raise ValueError("local llama-cpp-python runtime unavailable, check the install") from exc
        if not runtime_compatible(llama_cpp.__version__):
            raise ValueError(
                f"llama-cpp-python {llama_cpp.__version__} does not match the pinned runtime "
                f"(tested Windows AVX2 default is {RUNTIME})"
            )
        self.runtime_version = llama_cpp.__version__
        self.context = settings["context"]
        self.max_output_tokens = settings.get("max_output_tokens", OUTPUT_TOKENS)
        self.kv_type = settings.get("kv_type", "q8")
        self.device = settings.get("device", "cpu")
        self.gpu_layers = settings.get("gpu_layers", 0)
        self.template = TARGETS[settings["target"]].template
        self._prefix_cache = {}
        self._gbnf_cache = {}
        self._llama_cpp = llama_cpp

        use_gpu = self.device in ("metal", "cuda") and self.gpu_layers != 0
        if use_gpu and hasattr(llama_cpp, "llama_supports_gpu_offload") and not llama_cpp.llama_supports_gpu_offload():
            if settings.get("device_requested") in ("metal", "cuda"):
                raise RuntimeError(f"installed llama-cpp-python build does not support {self.device} offload")
            use_gpu = False
            self.device = "cpu"
            self.gpu_layers = 0

        kv_enum = {
            "f16": getattr(llama_cpp, "GGML_TYPE_F16", 1),
            "q8": getattr(llama_cpp, "GGML_TYPE_Q8_0", 8),
            "q4": getattr(llama_cpp, "GGML_TYPE_Q4_0", 2),
        }[self.kv_type]

        try:
            import psutil
            phys_cores = psutil.cpu_count(logical=False) or settings["threads"]
        except ImportError:
            phys_cores = settings["threads"]
        batch_threads = max(settings["threads"], min(phys_cores, 12))
        n_batch = min(256, self.context)
        n_ubatch = min(128, n_batch)

        kwargs = dict(
            model_path=str(path),
            n_ctx=self.context,
            n_batch=n_batch,
            n_ubatch=n_ubatch,
            n_threads=settings["threads"],
            n_threads_batch=batch_threads,
            n_gpu_layers=self.gpu_layers if use_gpu else 0,
            offload_kqv=use_gpu,
            op_offload=use_gpu,
            use_mmap=True,
            use_mlock=False,
            flash_attn=(self.kv_type != "f16") or use_gpu,
            no_perf=True,
            verbose=False,
        )
        if self.kv_type != "f16":
            kwargs["type_k"] = kv_enum
            kwargs["type_v"] = kv_enum

        start = perf_counter()
        try:
            self.model = llama_cpp.Llama(**kwargs)
        except OSError as exc:
            hint = (
                " On Windows AVX2 hosts, llama-cpp-python 0.3.29/0.3.38 CPU wheels can fail with "
                "illegal instructions; install 0.3.19."
                if sys.platform == "win32" else ""
            )
            raise RuntimeError(
                f"local model load failed, check the wheel instruction set against your CPU.{hint}"
            ) from exc
        except Exception as exc:
            raise RuntimeError("could not load the selected local model") from exc
        self.load_ms = round(1000 * (perf_counter() - start))

    def _prefix_tokens(self, instruction, history=None, examples=None):
        """Cache tokenized shared system + examples + prior turns prefix for KV reuse."""
        ex_turns = []
        if examples:
            for ex in examples:
                ex_turns.append(("user", ex["text"]))
                ex_turns.append(("assistant", json.dumps(ex["approved"])))
        prior = ex_turns + (list(history[:-1]) if history else [])
        key = (self.template, instruction, tuple(prior))
        cached = self._prefix_cache.get(key)
        if cached is not None:
            return cached
        if len(self._prefix_cache) >= 16:
            self._prefix_cache.clear()
        if self.template == "granite":
            tokens = []
            for role, content in [("system", instruction), *prior]:
                tokens.extend(self.model.tokenize(f"<|start_of_role|>{role}<|end_of_role|>".encode("utf-8"), add_bos=False, special=True))
                tokens.extend(self.model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
                tokens.extend(self.model.tokenize(b"<|end_of_text|>\n", add_bos=False, special=True))
            tokens.extend(self.model.tokenize(b"<|start_of_role|>user<|end_of_role|>", add_bos=False, special=True))
        elif self.template == "olmo":
            parts = [f"<|system|>\n{instruction}"]
            for role, content in prior:
                parts.append(f"<|{role}|>\n{content}")
            parts.append("<|user|>\n")
            tokens = [self.model.token_eos()] + self.model.tokenize("\n".join(parts).encode("utf-8"), add_bos=False, special=False)
        elif self.template == "chatml":
            tokens = []
            for role, content in [("system", instruction), *prior]:
                tokens.extend(self.model.tokenize(f"<|im_start|>{role}\n".encode("utf-8"), add_bos=False, special=True))
                tokens.extend(self.model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
                tokens.extend(self.model.tokenize(b"<|im_end|>\n", add_bos=False, special=True))
            tokens.extend(self.model.tokenize(b"<|im_start|>user\n", add_bos=False, special=True))
        elif self.template == "llama3":
            tokens = [self.model.token_bos()]
            for role, content in [("system", instruction), *prior]:
                tokens.extend(self.model.tokenize(f"<|start_header_id|>{role}<|end_header_id|>\n\n".encode("utf-8"), add_bos=False, special=True))
                tokens.extend(self.model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
                tokens.extend(self.model.tokenize(b"<|eot_id|>", add_bos=False, special=True))
            tokens.extend(self.model.tokenize(b"<|start_header_id|>user<|end_header_id|>\n\n", add_bos=False, special=True))
        else:
            tokens = None
        self._prefix_cache[key] = tokens
        return tokens

    def tokens(self, instruction, text, reserve=None, history=None, examples=None):
        reserve = self.max_output_tokens if reserve is None else reserve
        prefix = self._prefix_tokens(instruction, history, examples)
        if prefix is not None:
            user_text = history[-1][1] if history else text
            if self.template == "granite":
                tokens = (
                    prefix
                    + self.model.tokenize(user_text.encode("utf-8"), add_bos=False, special=False)
                    + self.model.tokenize(b"<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>", add_bos=False, special=True)
                )
            elif self.template == "olmo":
                tokens = prefix + self.model.tokenize(f"{user_text}\n<|assistant|>\n".encode("utf-8"), add_bos=False, special=False)
            elif self.template == "chatml":
                tokens = (
                    prefix
                    + self.model.tokenize(user_text.encode("utf-8"), add_bos=False, special=False)
                    + self.model.tokenize(b"<|im_end|>\n<|im_start|>assistant\n", add_bos=False, special=True)
                )
            elif self.template == "llama3":
                tokens = (
                    prefix
                    + self.model.tokenize(user_text.encode("utf-8"), add_bos=False, special=False)
                    + self.model.tokenize(b"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_bos=False, special=True)
                )
            else:
                merged = []
                if examples:
                    for ex in examples:
                        merged.extend([("user", ex["text"]), ("assistant", json.dumps(ex["approved"]))])
                merged.extend(history if history else [("user", text)])
                tokens = _format_messages(self.model, self.template, instruction, text, merged)
        else:
            merged = []
            if examples:
                for ex in examples:
                    merged.extend([("user", ex["text"]), ("assistant", json.dumps(ex["approved"]))])
            merged.extend(history if history else [("user", text)])
            tokens = _format_messages(self.model, self.template, instruction, text, merged)
        if len(tokens) + reserve > self.context:
            raise ValueError(f"input exceeds the fitted context with {reserve} tokens reserved")
        return tokens

    def _grammar_for(self, schema):
        from llama_cpp import LlamaGrammar
        from llama_cpp.llama_grammar import json_schema_to_gbnf

        # Field order in JSON Schema directly controls autoregressive GBNF field order; never sort_keys!
        key = json.dumps(schema, separators=(",", ":"))
        gbnf = self._gbnf_cache.get(key)
        if gbnf is None:
            if len(self._gbnf_cache) >= 32:
                self._gbnf_cache.clear()
            gbnf = json_schema_to_gbnf(key)
            self._gbnf_cache[key] = gbnf
        return LlamaGrammar.from_string(gbnf, verbose=False)

    def prime(self, instruction, examples=None):
        """Prefill only the shared prefix. Sampling starts with the first actual request."""
        tokens = self._prefix_tokens(instruction, examples=examples)
        if tokens:
            if len(tokens) >= self.context:
                raise ValueError("system prompt exceeds the fitted context")
            self.model.reset()
            self.model.eval(tokens)

    def _decode(self, tokens, *, cancelled=None, on_token=None, **options):
        from llama_cpp import StoppingCriteriaList

        interrupted = False

        def stop(*_):
            nonlocal interrupted
            interrupted = interrupted or bool(cancelled and cancelled())
            return interrupted

        if stop():
            raise _GenerationCancelled("cancelled")
        response = self.model.create_completion(
            prompt=tokens, stopping_criteria=StoppingCriteriaList([stop]),
            stream=on_token is not None, **options,
        )
        if on_token is None:
            # llama.cpp uses the normal "stop" reason for a stopping criterion too.
            if stop():
                raise _GenerationCancelled("cancelled")
            self.completion_tokens = (response.get("usage") or {}).get("completion_tokens")
            return response["choices"][0]
        parts = []
        finish = None
        self.completion_tokens = 0
        for chunk in response:
            if stop():
                raise _GenerationCancelled("cancelled")
            choice = chunk["choices"][0]
            piece = choice["text"]
            if piece:
                parts.append(piece)
                # A decoded UTF-8 fragment can span several sampled tokens. The KV
                # position excludes the current sample, which has not been fed back yet.
                self.completion_tokens = max(self.completion_tokens, self.model.n_tokens - len(tokens) + 1)
                on_token(piece, self.completion_tokens)
            finish = choice.get("finish_reason") or finish
        if stop():
            raise _GenerationCancelled("cancelled")
        return {"text": "".join(parts), "finish_reason": finish}

    def complete(self, instruction, text, limit, grammar=None, cancelled=None, history=None, *, on_token=None):
        from llama_cpp import LlamaGrammar
        tokens = self.tokens(instruction, text, reserve=limit, history=history)
        constraints = LlamaGrammar.from_string(grammar, verbose=False) if grammar else None
        choice = self._decode(
            tokens, grammar=constraints, temperature=0, seed=42, cancelled=cancelled, on_token=on_token,
            repeat_penalty=1.05, max_tokens=limit,
            stop=["<|endoftext|>", "<|end_of_text|>", "<|user|>", "<|im_end|>", "<|eot_id|>", "<end_of_turn>"],
        )
        if choice["finish_reason"] != "stop" or not choice["text"].strip():
            raise RuntimeError("incomplete response, shorten the request or split the task")
        return choice["text"].strip()

    def generate(self, tokens, schema, *, temperature=0.0, seed=42, max_tokens=None,
                 on_token=None, cancelled=None):
        limit = self.max_output_tokens if max_tokens is None else max_tokens
        start = perf_counter()
        try:
            choice = self._decode(
                tokens, grammar=self._grammar_for(schema), temperature=temperature, seed=seed,
                max_tokens=limit, repeat_penalty=1.0, on_token=on_token, cancelled=cancelled,
            )
            if choice["finish_reason"] != "stop":
                raise RuntimeError("incomplete generation")
            return choice["text"], round(1000 * (perf_counter() - start))
        except _GenerationCancelled:
            raise
        except Exception as exc:
            if cancelled and cancelled():
                raise _GenerationCancelled("cancelled") from exc
            raise RuntimeError("local generation failed or exceeded its limit") from exc

    def close(self):
        if hasattr(self, "model") and self.model is not None:
            self.model.close()
            self.model = None


def validate_loopback_endpoint(endpoint):
    parsed = urlparse(endpoint)
    if parsed.scheme not in ("http", "https") or parsed.hostname not in _LOOPBACK_HOSTS:
        raise ValueError(
            "openai-compat backend is restricted to loopback (http://127.0.0.1:... or http://localhost:...); "
            "hosted inference is not permitted"
        )
    return endpoint.rstrip("/")


def _strict_compatible(schema):
    """Use strict output only for closed objects with all properties required."""
    if not isinstance(schema, dict) or "oneOf" in schema:
        return False
    if schema.get("type") == "object":
        fields = schema.get("properties", {})
        return (schema.get("additionalProperties") is False
                and set(fields) == set(schema.get("required", []))
                and all(_strict_compatible(field) for field in fields.values()))
    return "items" not in schema or _strict_compatible(schema["items"])


class OpenAICompatEngine:
    """Optional loopback-only OpenAI-compatible runtime backend (Ollama, llama-server, vLLM, LM Studio).

    Warning: a live local server cannot be SHA-256 weight-pinned like a local GGUF file.
    """
    unpinned_weights = True

    def __init__(self, endpoint, model_name, settings):
        self.endpoint = validate_loopback_endpoint(endpoint)
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("specify --model-name for the openai-compat backend")
        self.model_name = model_name.strip()
        self.context = settings.get("context", 2048)
        self.max_output_tokens = settings.get("max_output_tokens", OUTPUT_TOKENS)
        validate_output_limit(self.max_output_tokens)
        self.runtime_version = "openai-compat"
        self.device = "local-server"
        self.gpu_layers = 0
        self.load_ms = 0

    def tokens(self, instruction, text, reserve=None, history=None, examples=None):
        messages = []
        if instruction:
            messages.append({"role": "system", "content": instruction})
        if examples:
            for ex in examples:
                messages.append({"role": "user", "content": ex["text"]})
                messages.append({"role": "assistant", "content": json.dumps(ex["approved"])})
        if history:
            for role, content in history:
                messages.append({"role": role, "content": content})
        else:
            messages.append({"role": "user", "content": text})
        self.prompt_budget(messages, reserve)
        return messages

    def prompt_budget(self, messages, reserve=None):
        # No tokenizer API is guaranteed. Budget one token per UTF-8 byte plus chat framing.
        count = sum(len(m["content"].encode("utf-8")) + 16 for m in messages) + 16
        limit = self.max_output_tokens if reserve is None else reserve
        if count + limit > self.context:
            raise ValueError(f"input exceeds the fitted context with {limit} tokens reserved")
        return count

    def _post(self, payload):
        from urllib.error import HTTPError, URLError
        from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

        class NoRedirect(HTTPRedirectHandler):
            def redirect_request(self, *args):
                return None

        url = self.endpoint + ("/chat/completions" if self.endpoint.endswith("/v1") else "/v1/chat/completions")
        data = json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (HTTPError, URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"local server call failed at {url}: {exc}") from exc

    def generate(self, messages, schema, *, temperature=0.0, seed=42, max_tokens=None):
        limit = self.max_output_tokens if max_tokens is None else max_tokens
        start = perf_counter()
        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": limit,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "carryform_decision", "strict": _strict_compatible(schema), "schema": schema},
            },
        }
        body = self._post(payload)
        self.completion_tokens = None
        if not isinstance(body, dict):
            raise RuntimeError("malformed local server response")
        usage = body.get("usage")
        count = usage.get("completion_tokens") if isinstance(usage, dict) else None
        if type(count) is int and count >= 0:
            self.completion_tokens = count
        try:
            choice = body["choices"][0]
            if choice["finish_reason"] != "stop":
                raise RuntimeError("local generation did not complete")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("empty local server response")
            return content.strip(), round(1000 * (perf_counter() - start))
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("malformed local server response") from exc

    def close(self):
        return None
