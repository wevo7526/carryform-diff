"""Process lifetime and resource limits for supervised local executables."""
import os
import signal
import subprocess
import sys


def clean_env():
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE") if k in os.environ}
    if "SYSTEMROOT" in env:
        env["PATH"] = os.path.join(env["SYSTEMROOT"], "System32")
    return env


def _restrict_suspended_child(handle):
    """Lower only the new worker's token before any of its code runs."""
    import ctypes as c
    from ctypes import wintypes as w
    kernel = c.WinDLL("kernel32", use_last_error=True)
    security = c.WinDLL("advapi32", use_last_error=True)

    class Label(c.Structure):
        _fields_ = [("sid", c.c_void_p), ("attributes", w.DWORD)]

    class Privilege(c.Structure):
        _fields_ = [("low", w.DWORD), ("high", w.LONG), ("attributes", w.DWORD)]

    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())

    def query(kind):
        size = w.DWORD()
        security.GetTokenInformation(token, kind, None, 0, c.byref(size))
        check(0 < size.value <= 65536)
        buffer = c.create_string_buffer(size.value)
        check(security.GetTokenInformation(token, kind, buffer, len(buffer), c.byref(size)))
        return buffer

    token, low = w.HANDLE(), c.c_void_p()
    # TOKEN_QUERY | TOKEN_ADJUST_PRIVILEGES | TOKEN_ADJUST_DEFAULT
    check(security.OpenProcessToken(handle, 0xa8, c.byref(token)))
    try:
        if w.DWORD.from_buffer(query(20)).value:  # TokenElevation
            raise RuntimeError("run the local worker as a standard user")
        check(security.ConvertStringSidToSidW("S-1-16-4096", c.byref(low)))
        label = Label(low, 0x20)  # SE_GROUP_INTEGRITY
        check(security.SetTokenInformation(token, 25, c.byref(label),
                                            c.sizeof(label) + security.GetLengthSid(low)))
        current = query(25)  # TokenIntegrityLevel
        check(security.EqualSid(low, c.c_void_p(Label.from_buffer(current).sid)))
        # Permanently remove privileges except directory traversal from this child.
        traversal = Privilege()
        check(security.LookupPrivilegeValueW(None, "SeChangeNotifyPrivilege", c.byref(traversal)))
        for verify in (False, True):
            data = query(3)  # TokenPrivileges
            entries = (Privilege * w.DWORD.from_buffer(data).value).from_buffer(data, c.sizeof(w.DWORD))
            for entry in entries:
                if (entry.low, entry.high) == (traversal.low, traversal.high):
                    entry.attributes &= 2  # preserve enabled state
                elif verify:
                    raise RuntimeError("cannot remove worker privileges")
                else:
                    entry.attributes = 4  # SE_PRIVILEGE_REMOVED
            if not verify:
                check(security.AdjustTokenPrivileges(token, False, data, 0, None, None))
    finally:
        if low:
            kernel.LocalFree(low)
        kernel.CloseHandle(token)


def confine_windows(process, memory=None, resident=None, *, active=1, supervisor=False):
    import ctypes as c
    from ctypes import wintypes as w
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    job = w.HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise c.WinError(c.get_last_error())

    class Limits(c.Structure):
        _fields_ = [("time", c.c_longlong * 2), ("flags", w.DWORD), ("minimum", c.c_size_t),
                    ("maximum", c.c_size_t), ("active", w.DWORD), ("affinity", c.c_size_t),
                    ("priority", w.DWORD), ("scheduling", w.DWORD), ("io", c.c_ulonglong * 6),
                    ("process_memory", c.c_size_t), ("other", c.c_size_t * 3)]

    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())

    try:
        handle = w.HANDLE(int(process._handle))
        limits = Limits(flags=0x2000 | 8, active=active)  # KILL_ON_JOB_CLOSE | ACTIVE_PROCESS
        if memory:
            limits.flags |= 0x100
            limits.process_memory = memory << 20
        ui = w.DWORD(0xff)
        # ENABLE | HARD_CAP, expressed in hundredths of a percent.
        cpu = (w.DWORD * 2)(5, 9000 if supervisor else 5000)
        for kind, value in ((9, limits), (4, ui), (15, cpu)):
            check(kernel.SetInformationJobObject(job, kind, c.byref(value), c.sizeof(value)))
        check(kernel.AssignProcessToJobObject(job, handle))
        if resident:
            minimum, maximum, flags = c.c_size_t(), c.c_size_t(), w.DWORD()
            cap = resident << 20
            check(kernel.GetProcessWorkingSetSizeEx(handle, c.byref(minimum), c.byref(maximum), c.byref(flags)))
            check(kernel.SetProcessWorkingSetSizeEx(handle, minimum, c.c_size_t(cap), 4))
            check(kernel.GetProcessWorkingSetSizeEx(handle, c.byref(minimum), c.byref(maximum), c.byref(flags)))
            if maximum.value != cap or not flags.value & 4:
                raise RuntimeError("cannot enforce the worker working-set limit")
        # The verified Rust parent needs a standard token for AppContainer creation.
        # Its only model process is born inside a no-capability AppContainer.
        if not supervisor:
            _restrict_suspended_child(handle)
        import psutil
        psutil.Process(process.pid).resume()
        return job
    except BaseException:
        kernel.CloseHandle(job)
        raise


class Child:
    def __init__(self, argv, *, memory=None, resident=None, supervisor=False, **kwargs):
        win = sys.platform == "win32"
        self.job = None
        self.process = subprocess.Popen(argv, creationflags=(subprocess.CREATE_NO_WINDOW | 4) if win else 0,
                                        start_new_session=not win, **kwargs)
        if win:
            try:
                self.job = confine_windows(self.process, memory, resident, active=2 if supervisor else 1, supervisor=supervisor)
            except BaseException:
                self.close()
                raise

    def close(self):
        p = self.process
        if self.job:
            import ctypes
            ctypes.windll.kernel32.CloseHandle(self.job)
            self.job = None
        if p.poll() is None:
            if sys.platform == "win32":
                p.kill()
            else:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        p.wait(timeout=5)
        for stream in (p.stdin, p.stdout, p.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
