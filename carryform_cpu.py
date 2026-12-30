"""One explicitly pinned OLMo 2 CPU target. Only fetch() uses the network."""
from dataclasses import dataclass
import hashlib
import json
import os
import sys
from time import perf_counter


MIB = 1 << 20
REVISION = "62f8c199538474c3e33ed5d7e0580abd66686a27"
REPO = "allenai/OLMo-2-0425-1B-Instruct-GGUF"
RUNTIME = "0.3.19"
OUTPUT_TOKENS = 128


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

    @property
    def url(self):
        name = f"{self.stem}-{self.quant}.gguf"
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{name}"


TARGETS = {
    "olmo2-1b-q4": Target("Q4_K_M", 935515296,
        "abd8187934a438fbf7cfff0a1de5b9d2793ce913f158794df1951dcba6c93cc6"),
    "olmo2-1b-q8": Target("Q8_0", 1581667488,
        "4a180742923d27d2434e53062b21f508257a5ee15abda398a3db13385e33d6e6"),
    "olmo2-7b-q4": Target("Q4_K_M", 4472020256,
        "e08112e5f84aab7c05fa6e713c58e5214cd5d8e32ed773ff3354b006eed41b95",
        repo="allenai/OLMo-2-1124-7B-Instruct-GGUF", revision="caedbd2dcb1a9aa5ee9450a091c5db5632aebccb",
        stem="olmo-2-1124-7B-instruct", kv_heads=32, layers=32),
}


def verify(path, target):
    if not path.is_file():
        raise ValueError("local GGUF missing, restore the selected file")
    if path.stat().st_size != target.size:
        raise ValueError("wrong GGUF size for this target")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(MIB), b""):
            digest.update(chunk)
    if digest.hexdigest() != target.sha256:
        raise ValueError("wrong GGUF SHA-256 for this target")


def fetch(key, path):
    from http.client import HTTPException
    from urllib.request import urlopen

    target = TARGETS[key]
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


def plan(key, available, cores, budget=None, context=None, threads=None):
    # FP16 K and V, 128 values per head.
    # Reserve space for the OS separately from an estimated runtime allowance.
    if budget is not None and budget <= 0:
        raise ValueError("memory budget must be positive")
    if threads is not None and not 1 <= threads <= cores:
        raise ValueError(f"select between 1 and {cores} CPU threads")
    usable = max(0, available - 1024)
    if budget is not None:
        usable = min(usable, budget)
    target = TARGETS[key]
    weights = (target.size + MIB - 1) // MIB
    allowance = 640 if target.layers == 16 else 1536
    options = (4096, 2048, 1024, 512)
    if context is not None and context not in options:
        raise ValueError("unsupported context")
    for tokens in options if context is None else [context]:
        cache = tokens * 2 * target.layers * target.kv_heads * 128 * 2 // MIB
        estimate = weights + cache + allowance
        if estimate <= usable:
            break
    return dict(target=key, available_mib=available, usable_mib=usable,
                weights_mib=weights, kv_mib=cache, runtime_allowance_mib=allowance,
                estimated_mib=estimate, context=tokens, threads=threads or min(4, cores),
                fits=estimate <= usable)


def peak_mib():
    if sys.platform == "win32":
        import psutil
        return round(psutil.Process().memory_info().peak_wset / MIB, 1)
    import resource
    scale = MIB if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)


class Engine:
    def __init__(self, path, settings):
        try:
            import llama_cpp
        except (ImportError, OSError) as exc:
            raise ValueError("CPU runtime unavailable, check the local install") from exc
        if llama_cpp.__version__ != RUNTIME:
            raise ValueError(f"install llama-cpp-python {RUNTIME} for this recipe")
        self.context = settings["context"]
        start = perf_counter()
        try:
            self.model = llama_cpp.Llama(
                model_path=str(path), n_ctx=self.context, n_batch=128, n_ubatch=128,
                n_threads=settings["threads"], n_threads_batch=settings["threads"],
                n_gpu_layers=0, offload_kqv=False, op_offload=False, verbose=False,
            )
        except OSError as exc:
            raise RuntimeError("CPU load failed, check the wheel's instruction set against your CPU") from exc
        except Exception as exc:
            raise RuntimeError("could not load the selected local model") from exc
        self.load_ms = round(1000 * (perf_counter() - start))

    def tokens(self, instruction, text):
        # Ai2's tokenizer template. Encode all user data without parsing special tokens.
        prompt = f"<|system|>\n{instruction}\n<|user|>\n{text}\n<|assistant|>\n"
        tokens = [self.model.token_eos()]  # OLMo 2 uses <|endoftext|> as BOS and EOS.
        tokens.extend(self.model.tokenize(prompt.encode("utf-8"), add_bos=False, special=False))
        if len(tokens) + OUTPUT_TOKENS > self.context:
            raise ValueError(f"input exceeds the fitted context with {OUTPUT_TOKENS} tokens reserved")
        return tokens

    def generate(self, tokens, schema, *, temperature=0.0, seed=42):
        from llama_cpp import LlamaGrammar

        start = perf_counter()
        try:
            grammar = LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)
            self.model.reset()
            result = self.model.create_completion(
                prompt=tokens, grammar=grammar, temperature=temperature, seed=seed,
                max_tokens=OUTPUT_TOKENS, repeat_penalty=1.0,
            )
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise RuntimeError("incomplete generation")
            return choice["text"], round(1000 * (perf_counter() - start))
        except Exception as exc:
            raise RuntimeError("local generation failed or exceeded its limit") from exc
