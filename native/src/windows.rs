use std::{
    ffi::{OsStr, OsString},
    io::{self, Error},
    mem::{size_of, zeroed},
    net::TcpStream,
    os::windows::{ffi::OsStrExt, io::FromRawSocket, process::CommandExt},
    path::Path,
    process::Command,
    ptr::{null, null_mut},
};
use windows_sys::Win32::{
    Foundation::*,
    Networking::WinSock::*,
    Security::{
        Authorization::ConvertSidToStringSidW,
        Isolation::{CreateAppContainerProfile, DeleteAppContainerProfile},
        *,
    },
    System::Memory::{GetProcessWorkingSetSizeEx, SetProcessWorkingSetSizeEx},
    System::Threading::*,
};

fn wide(s: impl AsRef<OsStr>) -> Vec<u16> {
    s.as_ref().encode_wide().chain(Some(0)).collect()
}

struct Capsule(Vec<u16>);
impl Drop for Capsule {
    fn drop(&mut self) {
        unsafe {
            DeleteAppContainerProfile(self.0.as_ptr());
        }
    }
}
pub struct Worker(pub PROCESS_INFORMATION, #[allow(dead_code)] Capsule);
impl Worker {
    pub fn status(&self) -> u32 {
        unsafe {
            let mut code = 0;
            GetExitCodeProcess(self.0.hProcess, &mut code);
            code
        }
    }
    pub fn id(&self) -> u32 {
        self.0.dwProcessId
    }
    pub fn alive(&self) -> bool {
        unsafe { WaitForSingleObject(self.0.hProcess, 0) == WAIT_TIMEOUT }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        unsafe {
            TerminateProcess(self.0.hProcess, 1);
            WaitForSingleObject(self.0.hProcess, 5000);
            CloseHandle(self.0.hThread);
            CloseHandle(self.0.hProcess);
        }
    }
}

fn acl(dir: &Path, opts: &[&str]) -> io::Result<()> {
    let exe = std::path::PathBuf::from(
        std::env::var_os("SYSTEMROOT").ok_or(Error::other("system root"))?,
    )
    .join("System32/icacls.exe");
    let output = Command::new(exe)
        .env_remove("LLAMA_API_KEY")
        .arg(dir)
        .args(opts)
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map_err(|e| Error::other(format!("acl: {e}")))?;
    if !output.status.success() {
        return Err(Error::other("staging ACL failed"));
    }
    Ok(())
}

// Only apply permissions to the fresh, private staging directory. No global
// exemption, package registration, or ACL change to the operator's originals.
pub fn start(dir: &Path, args: &[String], name: &str, resident: usize) -> io::Result<Worker> {
    let work = dir.join("state");
    let exe = dir.join("llama-server.exe");
    let mut cmd = OsString::from("llama-server.exe");
    for s in args {
        if s.contains(['"', '\0']) {
            return Err(Error::other("invalid argument"));
        }
        cmd.push(" \"");
        cmd.push(s);
        cmd.push("\"");
    }
    unsafe {
        let mut sid = null_mut();
        let label = wide(format!("Carryform.{}", name));
        if CreateAppContainerProfile(
            label.as_ptr(),
            label.as_ptr(),
            label.as_ptr(),
            null(),
            0,
            &mut sid,
        ) != 0
        {
            return Err(Error::other("AppContainer identity unavailable"));
        }
        let scope = Capsule(label);
        let mut text = null_mut();
        if ConvertSidToStringSidW(sid, &mut text) == 0 {
            return Err(Error::last_os_error());
        }
        let mut len = 0;
        while *text.add(len) != 0 {
            len += 1
        }
        let id = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
        LocalFree(text.cast());
        acl(dir, &["/grant", &format!("*{}:(OI)(CI)(RX)", id)])?;
        acl(&work, &["/grant", &format!("*{}:(OI)(CI)(M)", id)])?;
        acl(&work, &["/setintegritylevel", "(OI)(CI)L"])?;
        let caps = SECURITY_CAPABILITIES {
            AppContainerSid: sid,
            Capabilities: null_mut(),
            CapabilityCount: 0,
            Reserved: 0,
        };
        let mut size = 0;
        InitializeProcThreadAttributeList(null_mut(), 1, 0, &mut size);
        let mut storage = vec![0usize; size / size_of::<usize>() + 1];
        let attrs = storage.as_mut_ptr().cast();
        if InitializeProcThreadAttributeList(attrs, 1, 0, &mut size) == 0
            || UpdateProcThreadAttribute(
                attrs,
                0,
                PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES as usize,
                (&caps as *const SECURITY_CAPABILITIES).cast(),
                size_of::<SECURITY_CAPABILITIES>(),
                null_mut(),
                null(),
            ) == 0
        {
            return Err(Error::last_os_error());
        }
        let mut startup: STARTUPINFOEXW = zeroed();
        startup.StartupInfo.cb = size_of::<STARTUPINFOEXW>() as u32;
        startup.lpAttributeList = attrs;
        let mut pi: PROCESS_INFORMATION = zeroed();
        let success = CreateProcessW(
            wide(exe).as_ptr(),
            wide(cmd).as_mut_ptr(),
            null(),
            null(),
            0,
            CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
            null(),
            wide(dir).as_ptr(),
            &startup.StartupInfo,
            &mut pi,
        );
        let error = Error::last_os_error();
        DeleteProcThreadAttributeList(attrs);
        FreeSid(sid);
        if success == 0 {
            return Err(Error::other(format!("CreateProcessW: {error}")));
        }
        let child = Worker(pi, scope);
        let mut token = null_mut();
        if OpenProcessToken(child.0.hProcess, TOKEN_QUERY, &mut token) == 0 {
            return Err(Error::last_os_error());
        }
        let (mut is_app, mut n) = (0u32, 0);
        let ok = GetTokenInformation(
            token,
            TokenIsAppContainer,
            (&mut is_app as *mut u32).cast(),
            4,
            &mut n,
        );
        CloseHandle(token);
        if ok == 0 || is_app != 1 {
            return Err(Error::other("AppContainer not applied"));
        }
        if resident > 0 {
            let mut min = 0;
            let mut max = 0;
            let mut flags = 0;
            let cap = resident << 20;
            if GetProcessWorkingSetSizeEx(pi.hProcess, &mut min, &mut max, &mut flags) == 0
                || SetProcessWorkingSetSizeEx(pi.hProcess, min, cap, 4) == 0
                || GetProcessWorkingSetSizeEx(pi.hProcess, &mut min, &mut max, &mut flags) == 0
                || max != cap
                || flags & 4 == 0
            {
                return Err(Error::other("working-set cap unavailable"));
            }
        }
        if ResumeThread(child.0.hThread) == u32::MAX {
            return Err(Error::last_os_error());
        }
        Ok(child)
    }
}

pub fn init_sockets() -> io::Result<()> {
    unsafe {
        let mut data: WSADATA = zeroed();
        if WSAStartup(0x202, &mut data) != 0 {
            return Err(Error::other("local socket unavailable"));
        }
        Ok(())
    }
}

pub fn connect(path: &Path) -> io::Result<TcpStream> {
    unsafe {
        let mut addr: SOCKADDR_UN = zeroed();
        addr.sun_family = AF_UNIX;
        let bytes = path
            .to_str()
            .ok_or(Error::other("UTF-8 path required"))?
            .as_bytes();
        if bytes.len() >= addr.sun_path.len() {
            return Err(Error::other("local socket path too long"));
        }
        for (i, b) in bytes.iter().enumerate() {
            addr.sun_path[i] = *b as i8;
        }
        let fd = socket(AF_UNIX as i32, SOCK_STREAM, 0);
        if fd == INVALID_SOCKET {
            return Err(Error::last_os_error());
        }
        let stream = TcpStream::from_raw_socket(fd as _);
        if windows_sys::Win32::Networking::WinSock::connect(
            fd,
            (&addr as *const SOCKADDR_UN).cast(),
            size_of::<SOCKADDR_UN>() as i32,
        ) != 0
        {
            return Err(Error::from_raw_os_error(WSAGetLastError()));
        }
        Ok(stream)
    }
}
