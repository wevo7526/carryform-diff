"""Explicit, profile-owned KV storage. The caller owns the profile lock."""
from contextlib import contextmanager
from datetime import datetime, timezone, date
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile


def identity(value):
    data = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def _local(path, directory=False):
    info = path.lstat()
    if ((not stat.S_ISDIR(info.st_mode) if directory else not stat.S_ISREG(info.st_mode))
            or getattr(info, "st_file_attributes", 0) & 1024 or (not directory and info.st_nlink != 1)):
        raise ValueError("unsafe local KV storage")
    if os.name == "posix" and (info.st_mode & 0o077 or info.st_uid != os.getuid()):
        raise ValueError("KV storage must be private to the operator")
    return info


@contextmanager
def exclusive(directory):
    _local(directory, True)
    path = directory / ".owner.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os,"O_NOFOLLOW",0), 0o600)
    try:
        _local(path)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(fd,msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(fd,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def purge(root):
    root = Path(root).resolve(strict=True)
    if not any((root/file).is_file() for file in ("local.json","profile.json","authority.json")):
        raise ValueError("expected a local profile")
    folder = root/"kv_cache"
    if not folder.exists():
        return 0
    with exclusive(folder):
        files = list(entries(folder))
        for path in files:
            path.unlink()
    return len(files)


def entries(directory):
    for path in directory.iterdir():
        if path.name==".owner.lock":
            continue
        if not re.fullmatch(r"[a-f0-9]{64}\.kv|pending-[a-zA-Z0-9_-]+\.tmp", path.name):
            raise ValueError("unexpected file in reserved KV directory")
        _local(path)
        yield path


class SlotStore:
    def __init__(self, root, until, mib, binding):
        if type(mib) is not int or not 1 <= mib <= 16384:
            raise ValueError("choose a 1 to 16384 MiB KV quota")
        self.quota = mib << 20
        self.until = date.fromisoformat(until)
        self.root = Path(root).resolve(strict=True) / "kv_cache"
        if str(self.root).startswith(("//", "\\\\")):
            raise ValueError("use a local cache")
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.binding = identity([str(self.root), until, binding])
        with exclusive(self.root):
            self.prune()

    def path(self, key):
        return self.root / (identity([self.binding, key]) + ".kv")

    def prune(self, reserve=0):
        _local(self.root, True)
        today = datetime.now(timezone.utc).date()
        files = []
        for path in entries(self.root):
            info = _local(path)
            stale = path.suffix == ".tmp" or self.until < today
            if not stale:
                try:
                    with path.open("rb") as f:
                        header = json.loads(f.readline(1024))
                    stale = date.fromisoformat(header["until"]) < today
                except (KeyError, TypeError, ValueError):
                    stale = True
            if stale:
                path.unlink()
            else:
                files.append((info.st_mtime_ns, path, info.st_size))
        size = sum(item[2] for item in files)
        for _, path, length in sorted(files):
            if size + reserve <= self.quota:
                break
            path.unlink()
            size -= length
        if self.until < today:
            raise ValueError("KV permission expired")

    def put(self, key, source):
        with exclusive(self.root):
            return self._put(key, source)

    def _put(self, key, source):
        size = _local(source).st_size
        if size == 0 or size + 1024 > self.quota:
            raise ValueError("KV slot empty or exceeds the configured quota")
        self.prune(size + 1024)
        dest = self.path(key)
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _copy(f)[0]
            f.seek(0)
            header = dict(binding=self.binding, slot=dest.stem, sha256=digest, size=size, until=self.until.isoformat())
            with tempfile.NamedTemporaryFile(dir=self.root, prefix="pending-", suffix=".tmp", delete=False) as tmp:
                name = Path(tmp.name)
                try:
                    tmp.write(json.dumps(header).encode("ascii") + b"\n")
                    if _copy(f, tmp, size) != (digest, size):
                        raise ValueError("slot changed during save")
                    tmp.flush()
                    os.fsync(tmp.fileno())
                except BaseException:
                    tmp.close()
                    name.unlink(missing_ok=True)
                    raise
            try:
                os.replace(name, dest)
            finally:
                name.unlink(missing_ok=True)
        return size

    def get(self, key, target):
        with exclusive(self.root):
            return self._get(key, target)

    def _get(self, key, target):
        self.prune()
        path = self.path(key)
        if not path.exists():
            return False
        _local(path)
        with path.open("rb") as f:
            info = json.loads(f.readline(1024))
            if (info["binding"] != self.binding or info["slot"] != path.stem
                    or info["until"] != self.until.isoformat() or not 0 < info["size"] <= self.quota):
                raise ValueError("KV profile or release changed")
            with target.open("xb") as out:
                try:
                    if _copy(f, out, info["size"]) != (info["sha256"], info["size"]):
                        raise ValueError("KV content changed")
                except BaseException:
                    out.close()
                    target.unlink(missing_ok=True)
                    raise
        os.utime(path)
        return True


def _copy(stream, output=None, maximum=None):
    sha, size = hashlib.sha256(), 0
    for block in iter(lambda: stream.read(1 << 20), b""):
        size += len(block)
        if maximum is not None and size > maximum:
            raise ValueError("KV content too large")
        sha.update(block)
        if output:
            output.write(block)
    return sha.hexdigest(), size
