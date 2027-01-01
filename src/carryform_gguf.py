"""Read a bounded subset of a GGUF header from an inherited read-only descriptor."""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

INVALID = "Select a trusted single-file GGUF v3 model with a supported architecture and context."


def check(ok):
    if not ok:
        raise ValueError(INVALID)


def _read(f):
    size = os.fstat(f.fileno()).st_size
    end = min(size, 64 << 20)

    def take(n):
        check(n <= end - f.tell())
        data = f.read(n)
        check(len(data) == n)
        return data

    def number(n):
        return int.from_bytes(take(n), "little")

    def string():
        n = number(8)
        check(n <= 1 << 20)
        return take(n)

    fixed = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    magic, version, tensors, count = struct.unpack("<4sIQQ", take(24))
    check(magic == b"GGUF" and version == 3 and 0 < tensors <= 100000 and 0 < count <= 4096)
    values = {}
    for _ in range(count):
        key, kind = string().decode(), number(4)
        check(0 < len(key) <= 1024 and key not in values)
        if kind == 8:
            data = string()
            if key == "tokenizer.chat_template":
                check(0 < len(data) <= 131072)
                data.decode()
                value = hashlib.sha256(data).hexdigest()
            else:
                value = data.decode() if len(data) <= 256 else None
        elif kind == 9:
            element, n = number(4), number(8)
            check(n <= 1000000)
            value = None
            if element == 8:
                for _ in range(n):
                    string()
            elif key.endswith(".attention.head_count_kv") and element == 4 and n <= 1024:
                value = [number(4) for _ in range(n)]
            else:
                check(element in fixed)
                take(n * fixed[element])
        else:
            check(kind in fixed)
            value = number(fixed[kind])
            if kind not in (0, 2, 4, 10):
                value = None
        values[key] = value
    check(f.tell() + tensors * 24 < size)
    arch = values.get("general.architecture")
    check(values.get("general.type", "model") == "model" and values.get("split.count", 1) == 1
          and isinstance(arch, str) and re.fullmatch("[a-z0-9_-]{1,48}", arch))

    def field(key, default=0):
        x = values.get(arch + "." + key, default)
        check(type(x) is int)
        return x

    heads, layers = field("attention.head_count"), field("block_count")
    limit = field("context_length")
    check(0 < heads <= 1024 and 0 < layers <= 1024 and 512 <= limit <= 2**26)
    dim = field("attention.key_length", field("embedding_length") // heads)
    width = field("attention.value_length", dim)
    check(0 < dim <= 4096 and 0 < width <= 4096)
    kv = values.get(arch + ".attention.head_count_kv", heads)
    if type(kv) is int:
        kv = [kv] * layers
    check(isinstance(kv, list) and len(kv) == layers and all(0 <= n <= heads for n in kv) and max(kv))
    return dict(architecture=arch, layers=layers, kv_heads=max(kv), head_dim=dim, value_dim=width,
                kv_head_sum=sum(kv), max_ctx=limit, template_hash=values.get("tokenizer.chat_template"))


def inspect(path, context):
    from carryform_child import Child, clean_env
    with Path(path).open("rb") as stream:
        argv = [getattr(sys, '_base_executable', sys.executable), "-I", "-S", "-B", str(Path(__file__).resolve())]
        if os.name == "posix":
            from carryform_isolation import sandbox
            argv = sandbox(argv)
        child = Child(argv,
                      stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                      env=clean_env(), memory=128)
        try:
            try:
                data, _ = child.process.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                raise ValueError(INVALID) from None
            check(child.process.returncode == 0 and len(data) <= 2048)
            result = json.loads(data)
            check(result["max_ctx"] >= context)
            return result
        finally:
            child.close()


if __name__ == "__main__":
    if os.name == "posix":
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
        if sys.platform == "linux":
            resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
        if os.getuid() == 0:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)

    def guard(event, args):
        if event == "open" or event.startswith(("socket.", "subprocess.", "ctypes.", "os.")):
            raise PermissionError()

    sys.addaudithook(guard)
    print(json.dumps(_read(sys.stdin.buffer)))
