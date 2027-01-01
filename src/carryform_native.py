"""Bounded, private pipe from the host to its verified native supervisor."""
from contextlib import contextmanager
from base64 import b64decode
from hashlib import sha256
from http.client import HTTPResponse
import io
import json
import os
from pathlib import Path
import subprocess
import re
import shutil
import sys
import tempfile
import threading

from carryform_child import Child, clean_env


def supervisor():
    bundled = Path(sys.executable).parent / "supervisor" / "carryform-supervisor.exe"
    path = Path(os.environ.get("CARRYFORM_SUPERVISOR", bundled))
    if not path.is_absolute() or str(path).startswith(("//", "\\\\")) or path.is_symlink() or not path.is_file():
        raise ValueError("install the pinned Carryform Rust supervisor")
    expected = (os.environ.get("CARRYFORM_SUPERVISOR_SHA256", "") if "CARRYFORM_SUPERVISOR" in os.environ
                else path.with_suffix(".sha256").read_text("ascii").strip())
    if sha256(path.read_bytes()).hexdigest() != expected.lower():
        raise ValueError("supervisor identity mismatch")
    return path


class Frames(io.RawIOBase):
    def __init__(self, stream):
        self.stream = stream
        self.pending = b""
        self.done = False

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.done:
            return 0
        if not self.pending:
            line = self.stream.readline(22000)
            if not line or not line.endswith(b"\n"):
                raise RuntimeError("supervisor disconnected")
            if line == b".\n":
                self.done = True
                return 0
            self.pending = b64decode(line[:-1], validate=True)
        n = min(len(buffer), len(self.pending))
        buffer[:n] = self.pending[:n]
        self.pending = self.pending[n:]
        return n

    def makefile(self, mode):
        return io.BufferedReader(self)


def staging():
    root = Path(tempfile.gettempdir()).resolve() / "CarryformStage"
    root.mkdir(mode=0o700, exist_ok=True)
    if root.resolve() != root or str(root).startswith(("//", "\\\\")):
        raise ValueError("local staging directory required")
    return root


def reap():
    """Recover only abandoned launch leases. The OS unlocks the byte on process death."""
    if sys.platform != "win32":
        return
    import ctypes
    import msvcrt
    for lease in staging().glob("cf-*.lease"):
        if not re.fullmatch(r"cf-[a-z0-9_]{8}\.lease", lease.name) or lease.resolve() != lease:
            continue
        try:
            with lease.open("r+b") as handle:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                alias = handle.read(33).decode("ascii")
                folder = lease.with_suffix("")
                if not re.fullmatch("[a-f0-9]{32}", alias) or folder.resolve() != folder:
                    continue
                if folder.exists():
                    if any(not (p.name in ("weights.gguf","llama-server.exe","state") or p.suffix==".dll")
                           for p in folder.iterdir()):
                        continue
                    shutil.rmtree(folder)
                ctypes.windll.userenv.DeleteAppContainerProfile("Carryform." + alias)
            lease.unlink()
        except (OSError, UnicodeError):
            continue


class Supervisor:
    def __init__(self, config, key, memory):
        executable = supervisor()
        import msvcrt
        reap()
        self.tmp = tempfile.TemporaryDirectory(prefix="cf-", dir=staging())
        self.lease = Path(self.tmp.name).with_suffix(".lease")
        self.handle = self.lease.open("xb")
        msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
        self.handle.write(config["alias"].encode("ascii"))
        self.handle.flush()
        self.state = Path(self.tmp.name) / "state"
        self.owner = None
        env = clean_env()
        for name in ("LOCALAPPDATA","APPDATA","USERPROFILE","HOMEPATH","HOMEDRIVE","PROGRAMFILES",
                    "PROGRAMDATA","TEMP","TMP","USERNAME","USERDOMAIN","PUBLIC"):
            if name in os.environ:
                env[name] = os.environ[name]
        try:
            self.owner = Child([executable], cwd=self.tmp.name, env=dict(env, LLAMA_API_KEY=key),
                               memory=memory, supervisor=True, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.process = self.owner.process
            self._send(config)
            timer = threading.Timer(240, self.process.kill)
            timer.daemon = True
            timer.start()
            try:
                line = self.process.stdout.readline(32)
            finally:
                timer.cancel()
            if not line.strip().isdigit():
                raise RuntimeError("native worker unavailable. Check AppContainer, disk space and model pins")
            self.pid = int(line)
        except BaseException:
            self.close()
            raise

    def _send(self, payload):
        line = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        if len(line) >= 8 << 20:
            raise ValueError("supervisor request too large")
        self.process.stdin.write(line + b"\n")
        self.process.stdin.flush()

    @contextmanager
    def request(self, path, body=None, anonymous=False):
        self._send(dict(path=path, body=body, anonymous=anonymous))
        chunks = Frames(self.process.stdout)
        result = HTTPResponse(chunks)
        try:
            result.begin()
            yield result
        finally:
            result.close()
            # The HTTP parser may leave the final transport frame unread.
            if not chunks.done and self.process.poll() is None:
                while True:
                    line = self.process.stdout.readline(22000)
                    if not line or line == b".\n":
                        break

    def close(self):
        if self.owner:
            try:
                if self.process.poll() is None:
                    self.process.stdin.close()
                    self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                pass
            self.owner.close()
            self.owner = None
        try:
            self.tmp.cleanup()
        finally:
            self.handle.close()
        reap()
