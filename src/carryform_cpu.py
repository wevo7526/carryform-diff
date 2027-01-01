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


from carryform_accelerated import MlxOmlxBackend, VllmBackend
from carryform_server import (RUNTIME, InferenceBackend, LlamaServerBackend, _GenerationCancelled,
                              VolatileCache, events, interruptible)

MIB = 1 << 20
REVISION = "62f8c199538474c3e33ed5d7e0580abd66686a27"
REPO = "allenai/OLMo-2-0425-1B-Instruct-GGUF"
Engine = LlamaServerBackend
OUTPUT_TOKENS = 128
DEVICES = ("auto", "cpu", "metal", "cuda")
KV_TYPES = ("q8", "f16", "q4")
BACKENDS = ("llama-cpp", "mlx", "vllm", "openai-compat")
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
    max_ctx: int = 4096
    kv_head_sum: int = 0
    value_dim: int = 0
    parts: tuple = ()
    recurrent_mib: int = 0

    @property
    def url(self):
        name = self.filename or f"{self.stem}-{self.quant}.gguf"
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{name}"


# Keep US-developed Ai2 OLMo 2 as the default and preserve the verified targets first.
# Inventory-only layouts and family templates without a trusted single-file pin are explicitly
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
        overhead=1280, template="granite", max_ctx=131072,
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
    # SHA-256 pins from the corresponding repository LFS manifests. No weights in this package.
    "olmo3-7b-q4": Target(
        "Q4_K_M", 4471602048, "0de0bc63fae8a73a48e167be48f149c9544bd4af61d223cd3f331c6ea664c5c4",
        repo="unsloth/Olmo-3-7B-Instruct-GGUF", revision="a2a9ae53f5a95087616b3f45ca96e9d2631344ee",
        stem="Olmo-3-7B-Instruct", family="olmo3", layers=32, kv_heads=32, max_ctx=65536,
        overhead=1536, template="embedded"),
    "granite33-8b-q4": Target(
        "Q4_K_M", 4942873344, "77bcee066a76dcdd10d0d123c87e32c8ec2c74e31b6ffd87ebee49c9ac215dca",
        repo="ibm-granite/granite-3.3-8b-instruct-GGUF", revision="e40e9dd739c7be00fa965c16ce167088190ce114",
        stem="granite-3.3-8b-instruct", developer="IBM", family="granite3", layers=40, kv_heads=8,
        max_ctx=131072, overhead=1536, template="granite"),
    "granite4-micro-q4": Target(
        "Q4_K_M", 1942564512, "bcc78b9b25450101d1ad90d4b9a264e1bac892f534dfb76066f4eec792fdf023",
        repo="ibm-granite/granite-4.0-h-micro-GGUF", revision="4a3531463f3d8d2294ee6f629e2f691f15f8f5c3",
        stem="granite-4.0-h-micro", developer="IBM", family="granite4", layers=40, kv_heads=8,
        head_dim=64, kv_head_sum=32, max_ctx=131072, overhead=1280, recurrent_mib=256, template="embedded"),
    "granite4-tiny-q4": Target(
        "Q4_K_M", 4230976352, "5a38b08c441ae1adbafb1d2b8a7167e0d48734d83af68b268cefea1eec553dcd",
        repo="ibm-granite/granite-4.0-h-tiny-GGUF", revision="240a43d5efe7bdcfa4205b0019bb95e4cc6e5315",
        stem="granite-4.0-h-tiny", developer="IBM", family="granite4", layers=40, kv_heads=4,
        kv_head_sum=16, max_ctx=131072, overhead=1536, recurrent_mib=256, template="embedded"),
    "granite4-small-q4": Target(
        "Q4_K_M", 19476621984, "23c6019f2e6fa56eb8872ecf8d9d1e4b2ebf3c087fb5275257ea07602d2a38b6",
        repo="ibm-granite/granite-4.0-h-small-GGUF", revision="6522095069a86fc3186b8632850e4373dd850cac",
        stem="granite-4.0-h-small", developer="IBM", family="granite4", layers=40, kv_heads=8,
        kv_head_sum=32, max_ctx=131072, overhead=3072, recurrent_mib=512, template="embedded"),
    "gpt-oss-120b-mxfp4": Target(
        "MXFP4", 63387346208, "582bd40f6886200101f4c4ed9f25f3fe80cc14c86e9e2b37746cd8904a0c622d",
        repo="ggml-org/gpt-oss-120b-GGUF", revision="f59990363fbbb67f01bce03e5e7bf0929e3e320b",
        stem="gpt-oss-120b", developer="OpenAI", family="gpt-oss", layers=36, kv_heads=8,
        head_dim=64, max_ctx=131072, overhead=4096, template="embedded"),
    # Mixed attention layouts and split files are inventory only until verified on the target.
    "gemma4-e2b-q4": Target(
        "Q4_K_M", 3106738272, "740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8",
        repo="unsloth/gemma-4-E2B-it-GGUF", revision="0314792d7f1f7e229411f620751375812bb9faf2",
        stem="gemma-4-E2B-it", developer="Google", family="gemma4", layers=35, kv_heads=1,
        head_dim=512, max_ctx=131072, overhead=1536, template="embedded", verified_hash=False),
    "mistral-small4-q4": Target(
        "UD-Q4_K_M", 7875616+49299298464+24456006464, "",
        repo="unsloth/Mistral-Small-4-119B-2603-GGUF", revision="bd93c721735aa32c035c0f19e738cb3371fd56ff",
        stem="Mistral-Small-4-119B-2603", developer="Mistral AI", origin="EU", family="mistral4",
        layers=36, kv_heads=32, max_ctx=1048576, overhead=4096, template="embedded", verified_hash=False,
        parts=("fd3cc46082e4e64eb623eea4611b02583d1de4c20a59411bf1820925d5117dfe",
               "f357d8dc029824fa4515ae60d7a8b7e108546763614f16c00a1b4ea0cd94145c",
               "9dc960d67fb1ef23029d24878b4cf6c63b743ab26cf9137402549591bd770c50")),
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


def resolve_device(requested="auto", target=None, gpu_layers=None, *, detected=None):
    if requested not in DEVICES:
        raise ValueError(f"unsupported device {requested!r}, choose from {', '.join(DEVICES)}")
    if gpu_layers is not None and (type(gpu_layers) is not int or gpu_layers < -1):
        raise ValueError("gpu_layers must be -1 (all) or a non-negative integer")
    detected = detected or detect_device()
    if requested == "auto":
        # The installed GGUF release is CPU-only. Accelerator manifests select
        # their own device and do not use this planner.
        chosen = "cpu" if gpu_layers in (None, 0) else detected["device"]
        if chosen == "cpu" and gpu_layers:
            raise ValueError("GPU offload requested but unavailable")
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
    detected = detect_device()
    chosen_device, chosen_layers, accelerator = resolve_device(device, target, gpu_layers, detected=detected)
    if device in ("cuda", "metal") and not chosen_layers:
        raise ValueError(f"requested device {device} requires GPU offload")
    weights = (target.size + MIB - 1) // MIB
    # With mmap + quantized KV + flash attention, working-set overhead is leaner on q8/q4.
    allowance = target.overhead if kv_type == "f16" else max(448, int(target.overhead * 0.85))
    ceiling = min(target.max_ctx, 131072)
    if context is not None and (type(context) is not int or not 512 <= context <= ceiling):
        raise ValueError("unsupported context")
    options = sorted({min(ceiling, 32768), *(n for n in (512,1024,2048,4096,8192,16384) if n <= ceiling)}, reverse=True)
    heads = target.kv_head_sum or target.layers * target.kv_heads
    width = target.head_dim + (target.value_dim or target.head_dim)
    discrete = chosen_device == "cuda"
    free = detected.get("vram_mib") or 0
    # Approximate layer split including the output matrix. Metal uses host memory.
    fraction = (1 if chosen_layers == -1 else min(1, chosen_layers / (target.layers + 1))) if discrete else 0
    import math
    for tokens in options if context is None else [context]:
        cache = math.ceil(tokens * heads * width * KV_BYTES[kv_type] / MIB)
        allocated = weights + cache + target.recurrent_mib
        vram = math.ceil(allocated * fraction) + 512 if discrete else 0
        estimate = math.ceil(allocated * (1 - fraction)) + allowance
        if estimate <= usable and vram <= free:
            break
    fits = target.verified_hash and estimate <= usable and vram <= free
    status = ("unverified_hash" if not target.verified_hash else "insufficient_vram" if vram > free
              else "fits" if fits else "insufficient_ram")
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
        recurrent_mib=target.recurrent_mib,
        kv_type=kv_type,
        runtime_allowance_mib=allowance,
        estimated_mib=estimate,
        estimated_vram_mib=vram,
        available_vram_mib=free if discrete else None,
        context=tokens,
        threads=threads or default_threads,
        device=chosen_device,
        gpu_layers=chosen_layers,
        accelerator=accelerator,
        max_output_tokens=max_output_tokens,
        fits=fits,
    )


def peak_mib(engine=None):
    if isinstance(engine, (MlxOmlxBackend, VllmBackend)):
        return round(engine.peak_rss / MIB, 1)
    if isinstance(engine, LlamaServerBackend) and engine.child:
        info = engine.process.memory_info()
        return round(getattr(info, "peak_wset", info.rss) / MIB, 1)
    if sys.platform == "win32":
        import psutil
        return round(psutil.Process().memory_info().peak_wset / MIB, 1)
    import resource
    scale = MIB if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)


def _format_messages(model, template, instruction, text, history=None, *, prefix=False):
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
        for index, (role, content) in enumerate(turns):
            grole = "model" if role == "assistant" else "user"
            body = f"{instruction}\n\n{content}" if first and instruction and grole == "user" else content
            first = False
            tokens.extend(model.tokenize(f"<start_of_turn>{grole}\n".encode("utf-8"), add_bos=False, special=True))
            tokens.extend(model.tokenize(body.encode("utf-8"), add_bos=False, special=False))
            if prefix and index == len(turns)-1 and role=="user" and not content:
                return tokens
            tokens.extend(model.tokenize(b"<end_of_turn>\n", add_bos=False, special=True))
        tokens.extend(model.tokenize(b"<start_of_turn>model\n", add_bos=False, special=True))
        return tokens
    if template == "mistral":
        tokens = [model.token_bos()]
        first = True
        for index, (role, content) in enumerate(turns):
            if role == "user":
                body = f"{instruction}\n\n{content}" if first and instruction else content
                first = False
                tokens.extend(model.tokenize(b"[INST] ", add_bos=False, special=True))
                tokens.extend(model.tokenize(body.encode("utf-8"), add_bos=False, special=False))
                if prefix and index == len(turns)-1 and not content:
                    return tokens
                tokens.extend(model.tokenize(b" [/INST]", add_bos=False, special=True))
            else:
                tokens.extend(model.tokenize(content.encode("utf-8"), add_bos=False, special=False))
                tokens.append(model.token_eos())
        return tokens
    # Default: olmo template
    tokens = [model.token_eos()]
    for role, content in [("system",instruction), *turns]:
        if role not in ("system","user","assistant"):
            raise ValueError("unknown message role")
        tokens.extend(model.tokenize(f"<|{role}|>\n".encode(), add_bos=False, special=True))
        tokens.extend(model.tokenize(content.encode(), add_bos=False, special=False))
        tokens.extend(model.tokenize(b"\n", add_bos=False, special=False))
    tokens.extend(model.tokenize(b"<|assistant|>\n", add_bos=False, special=True))
    return tokens


def validate_loopback_endpoint(endpoint):
    parsed = urlparse(endpoint)
    if (parsed.scheme not in ("http", "https") or parsed.hostname not in _LOOPBACK_HOSTS
            or parsed.username is not None or parsed.password is not None or parsed.fragment
            or parsed.query or "\\" in endpoint or any(ord(c) <= 32 for c in endpoint)):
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


class OpenAICompatEngine(VolatileCache):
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

    def tokenize(self, messages):
        # This API takes messages natively. Do not invent a device tokenizer.
        self.prompt_budget(messages)
        return messages

    def prime_prefix(self, prefix_id, messages):
        self.tokenize(messages)

    def prime(self, instruction, examples=None):
        self.tokens(instruction, "", examples=examples)

    def _read(self, payload, streaming=False):
        from http.client import HTTPConnection, HTTPSConnection
        parsed = urlparse(self.endpoint)
        host = "127.0.0.1" if parsed.hostname == "localhost" else parsed.hostname
        conn = (HTTPSConnection if parsed.scheme == "https" else HTTPConnection)(host, parsed.port, timeout=120)
        path = parsed.path + ("/chat/completions" if parsed.path.endswith("/v1") else "/v1/chat/completions")
        self.connection = conn
        try:
            conn.request("POST", path, json.dumps(payload).encode(),
                         {"Content-Type":"application/json", "Connection":"close"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError("local server rejected the request")
                if streaming:
                    yield from events(response)
                else:
                    raw = response.read((4 << 20) + 1)
                    if len(raw) > 4 << 20:
                        raise RuntimeError("oversized local response")
                    yield json.loads(raw)
        finally:
            conn.close()
            self.connection = None

    def _post(self, payload):
        try:
            return list(self._read(payload))[0]
        except (OSError, ValueError) as exc:
            raise RuntimeError("local server unavailable") from exc

    def _stream(self, payload, on_token, cancelled):
        chunks = []
        finished = False
        usage = None
        for frame in interruptible(lambda:self._read(dict(payload, stream=True), True), cancelled, self.close):
            if frame.get("usage"):
                usage = frame["usage"]
            if frame.get("choices") == [] and usage:
                continue
            choices = frame.get("choices")
            if finished or not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError("malformed local stream")
            choice = choices[0]
            piece = choice.get("delta", {}).get("content")
            if piece:
                chunks.append(piece)
                if on_token:
                    on_token(piece, len(chunks))
            if choice.get("finish_reason") is not None:
                if choice["finish_reason"] != "stop":
                    raise RuntimeError("incomplete generation")
                finished = True
        if not finished:
            raise RuntimeError("incomplete generation")
        return {"usage":usage, "choices":[{"finish_reason":"stop","message":{"content":"".join(chunks)}}]}

    def generate(self, messages, schema=None, *, grammar_spec=None, temperature=0.0, seed=42, max_tokens=None,
                 on_token=None, cancelled=None, deterministic_audit=False, speculative_mode="none"):
        if deterministic_audit or speculative_mode != "none":
            raise ValueError("unmanaged servers cannot attest decoding settings")
        if grammar_spec is not None:
            schema = grammar_spec
        if not isinstance(schema, dict):
            raise ValueError("compatibility generation requires a JSON schema")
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
        body = self._stream(payload, on_token, cancelled) if on_token or cancelled else self._post(payload)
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
        connection = getattr(self, "connection", None)
        if connection:
            connection.close()
