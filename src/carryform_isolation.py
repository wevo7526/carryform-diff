"""Fail-closed OS launch policy for local stdio workers, including trusted MCP readers."""
import os
from pathlib import Path
import platform
import shutil
import sys


def _paths(command, extra):
    paths = {Path(sys.prefix), Path(sys.base_prefix), *map(Path, extra)}
    for part in command:
        p = Path(part)
        if p.is_absolute() and p.exists():
            paths.add(p)
    for path in paths:
        resolved = path.resolve(strict=True)
        if resolved == Path(resolved.anchor) or resolved == Path.home():
            raise ValueError("refusing a broad worker mount")
        yield resolved


def sandbox(command, *, reads=(), scratch=None, device=None):
    """No inherited shell. Only trusted installation paths can add read-only mounts."""
    command = list(map(str, command))
    if not Path(command[0]).is_absolute():
        raise ValueError("select an absolute local worker executable")
    allowed = set(_paths(command, reads))
    if sys.platform == "darwin":
        launcher = Path("/usr/bin/sandbox-exec")
        if not launcher.is_file():
            raise RuntimeError("Seatbelt launcher unavailable")
        rules = ["(version 1)", "(deny default)", "(allow process-exec process-fork signal sysctl-read)",
                 "(allow file-read-metadata)", "(allow file-read* (subpath \"/System\") (subpath \"/usr\") "
                 "(subpath \"/private/var/db/dyld\") (subpath \"/Library/Apple\") (subpath \"/dev\"))",
                 "(allow file-write* (literal \"/dev/null\"))"]
        if device == "metal":
            rules += ["(allow mach-lookup iokit-open)"]
        args = [str(launcher)]
        for i, path in enumerate(sorted(allowed)):
            args.extend(["-D", f"READ{i}={path}"])
            rules.append(f'(allow file-read* (subpath (param "READ{i}")))')
        if scratch:
            args.extend(["-D", "CACHE="+str(Path(scratch).resolve(strict=True))])
            rules.append('(allow file-read* file-write* (subpath (param "CACHE")))')
        rules.append("(deny network*)")
        return args + ["-p", "\n".join(rules), *command]
    if sys.platform != "linux":
        raise RuntimeError("no reviewed sandbox for this host")
    launcher = Path("/usr/bin/bwrap")
    if not launcher.is_file():
        raise RuntimeError("bubblewrap is required for isolated Linux workers")
    # bubblewrap creates the user, PID and network namespaces before executing Python.
    cmd = [str(launcher), "--unshare-all", "--die-with-parent", "--new-session",
           "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", "/dev/shm",
           "--cap-drop", "ALL", "--chdir", "/tmp"]
    for base in ("/usr","/bin","/sbin","/lib","/lib64","/etc/ld.so.cache","/etc/alternatives"):
        if os.path.exists(base):
            cmd += ["--ro-bind", base, base]
    for path in sorted(allowed):
        if not path.is_relative_to("/usr"):
            cmd += ["--ro-bind", str(path), str(path)]
    if scratch:
        folder = str(Path(scratch).resolve(strict=True))
        cmd += ["--bind", folder, folder]
    if device in ("cuda", "rocm"):
        cmd += ["--ro-bind","/sys","/sys"]
        devices = (["/dev/nvidia0","/dev/nvidiactl","/dev/nvidia-uvm","/dev/nvidia-uvm-tools"]
                   if device=="cuda" else ["/dev/kfd","/dev/dri/renderD128"])
        for dev in devices:
            if Path(dev).exists():
                cmd += ["--dev-bind", dev, dev]
    guard = Path(__file__).resolve()
    cmd += ["--ro-bind", str(guard), str(guard), "--", sys.executable, "-I", "-B", "-S", str(guard),
            str(len(allowed)), *map(str, sorted(allowed)), str(scratch or ""), *command]
    return cmd


def linux_guard(args):
    import ctypes as c
    import errno
    import stat
    if platform.machine() not in ("x86_64","aarch64"):
        raise RuntimeError("unsupported Landlock ABI")
    libc = c.CDLL(None, use_errno=True)
    def check(value):
        if value < 0:
            raise OSError(c.get_errno(), "Linux isolation failed")
        return value
    class Rule(c.Structure):
        _pack_ = 1
        _fields_ = [("allowed", c.c_uint64), ("parent", c.c_int)]
    count = int(args[0])
    readonly = list(args[1:count+1])
    scratch, command = args[count+1], args[count+2:]
    # Landlock ABI 3 includes truncation mediation. VFS mounts independently remain read-only.
    if check(libc.syscall(444, 0, 0, 1)) < 3:
        raise RuntimeError("Landlock ABI 3 required")
    handled = c.c_uint64((1 << 15) - 1)
    ruleset = check(libc.syscall(444, c.byref(handled), 8, 0))
    access = 1 | 4 | 8
    writable = handled.value & ~(1 | (1 << 6) | (1 << 11))
    for name in set(readonly + ["/usr","/bin","/lib","/lib64","/sbin","/etc","/sys","/proc","/dev","/tmp",scratch]):
        if not name or not os.path.exists(name):
            continue
        mask = writable if name in (scratch,"/tmp","/dev") else access
        if not stat.S_ISDIR(os.stat(name).st_mode):
            mask &= 1 | 2 | 4 | (1 << 14)
        fd = os.open(name, os.O_PATH | os.O_CLOEXEC)
        try:
            rule = Rule(mask, fd)
            check(libc.syscall(445, ruleset, 1, c.byref(rule), 0))
        finally:
            os.close(fd)
    check(libc.prctl(38, 1, 0, 0, 0))
    check(libc.syscall(446, ruleset, 0))
    os.close(ruleset)
    sec = c.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = c.c_void_p
    ctx = c.c_void_p(sec.seccomp_init(0x7fff0000))
    if not ctx:
        raise RuntimeError("seccomp unavailable")
    for syscall in ("ptrace","mount","umount2","unshare","setns","bpf","keyctl","kexec_load",
                    "open_by_handle_at","process_vm_writev","perf_event_open","userfaultfd"):
        nr = sec.seccomp_syscall_resolve_name(syscall.encode())
        if nr >= 0:
            check(sec.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0))
    check(sec.seccomp_load(ctx))
    sec.seccomp_release(ctx)
    os.execv(command[0], command)


if __name__ == "__main__":
    linux_guard(sys.argv[1:])
