//! Private stdio transport to a single preselected worker. No externally listening port.
#[cfg(windows)]
mod windows;
#[cfg(windows)]
mod managed {
    use super::windows;
    use base64::{engine::general_purpose::STANDARD, Engine};
    use serde::Deserialize;
    use serde_json::value::RawValue;
    use sha2::{Digest, Sha256};
    use std::{
        env, fs,
        io::{self, BufRead, Error, Read, Write},
        path::{Path, PathBuf},
        thread,
        time::{Duration, Instant},
    };

    const BUNDLE: &str = "8892b86f513674c761655b4c7fc8d68bfecf04a4d6f8c7670e41ec4f71e722ec";

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Launch {
        server: PathBuf,
        model: PathBuf,
        sha256: String,
        context: u32,
        threads: u32,
        kv: String,
        spec: String,
        alias: String,
        resident: usize,
        persistent: bool,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Request {
        path: String,
        body: Option<Box<RawValue>>,
        anonymous: bool,
    }

    fn require(ok: bool) -> io::Result<()> {
        if !ok {
            return Err(Error::other("runtime policy mismatch"));
        }
        Ok(())
    }
    fn digest(path: &Path) -> io::Result<String> {
        require(fs::symlink_metadata(path)?.is_file())?;
        let mut hash = Sha256::new();
        io::copy(&mut fs::File::open(path)?, &mut hash)?;
        Ok(format!("{:x}", hash.finalize()))
    }
    fn copy_checked(source: &Path, target: &Path) -> io::Result<String> {
        require(fs::symlink_metadata(source)?.is_file())?;
        let mut input = fs::File::open(source)?;
        let mut out = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(target)?;
        io::copy(&mut input, &mut out)?;
        drop(out);
        digest(target)
    }
    fn launch(s: &Launch, dir: &Path) -> io::Result<windows::Worker> {
        require(
            s.alias.len() == 32
                && s.alias.bytes().all(|b| b.is_ascii_hexdigit())
                && (512..=131072).contains(&s.context)
                && (1..=1024).contains(&s.threads)
                && matches!(s.kv.as_str(), "f16" | "q4_0" | "q8_0")
                && matches!(s.spec.as_str(), "none" | "ngram-simple")
                && (s.resident == 0 || (1280..=8192).contains(&s.resident)),
        )?;
        require(dir.is_absolute() && dir.read_dir()?.next().is_none())?;
        for path in [&s.server, &s.model, dir] {
            require(path.is_absolute() && path.to_string_lossy().as_bytes().get(1) == Some(&b':'))?;
        }
        let mut names = vec![];
        for entry in s.server.read_dir()? {
            let entry = entry?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| Error::other("bundle name"))?;
            if name == "llama-server.exe" || name.to_lowercase().ends_with(".dll") {
                names.push(name)
            }
        }
        names.sort();
        let mut hash = Sha256::new();
        for name in &names {
            let sha = copy_checked(&s.server.join(name), &dir.join(name))?;
            hash.update(format!("{} {}\n", sha, name));
        }
        require(format!("{:x}", hash.finalize()) == BUNDLE)?;
        require(copy_checked(&s.model, &dir.join("weights.gguf"))? == s.sha256)?;
        fs::create_dir(dir.join("state"))?;
        let mut args: Vec<String> = vec![
            "--offline",
            "--model",
            "weights.gguf",
            "--host",
            "state\\inference.sock",
            "--alias",
            &s.alias,
            "--parallel",
            "1",
            "--threads",
            &s.threads.to_string(),
            "--n-gpu-layers",
            "0",
            "--ctx-size",
            &s.context.to_string(),
            "--fit",
            "off",
            "--no-webui",
            "--no-mmproj",
            "--no-context-shift",
            "--flash-attn",
            "on",
            "--no-warmup",
            "--cache-ram",
            "0",
            "--cache-type-k",
            &s.kv,
            "--cache-type-v",
            &s.kv,
            "--spec-type",
            &s.spec,
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        if s.persistent {
            args.extend(["--slots".into(), "--slot-save-path".into(), "state".into()])
        } else {
            args.push("--no-slots".into())
        }
        windows::start(dir, &args, &s.alias, s.resident)
            .map_err(|e| Error::other(format!("worker: {e}")))
    }
    fn allowed(r: &Request, persistent: bool) -> bool {
        match (r.path.as_str(), r.anonymous, r.body.as_deref()) {
            ("/health", false, None) | ("/props", _, None) => true,
            ("/completion" | "/tokenize" | "/apply-template", false, Some(_)) => true,
            ("/slots/0?action=restore" | "/slots/0?action=save", false, Some(body)) => {
                persistent && body.get() == r#"{"filename":"cache.bin"}"#
            }
            _ => false,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn only_pinned_operations() {
            let mut r: Request=serde_json::from_str(r#"{"path":"/slots/0?action=save","body":{"filename":"cache.bin"},"anonymous":false}"#).unwrap();
            assert!(!allowed(&r, false));
            assert!(allowed(&r, true));
            r.path = "/slots/0?action=restore".into();
            assert!(allowed(&r, true));
            r.body = Some(RawValue::from_string(r#"{"filename":"other"}"#.to_owned()).unwrap());
            assert!(!allowed(&r, true));
            r.path = "/v1/models".into();
            assert!(!allowed(&r, true));
            r.path = "/completion".into();
            assert!(allowed(&r, true));
            r.anonymous = true;
            assert!(!allowed(&r, true));
        }

        #[test]
        fn preserve_schema_order() {
            let r: Request = serde_json::from_str(
                r#"{"path":"/completion","body":{"z":1,"a":2},"anonymous":false}"#,
            )
            .unwrap();
            assert_eq!(r.body.unwrap().get(), r#"{"z":1,"a":2}"#);
        }
    }

    pub fn run() -> io::Result<()> {
        let secret = env::var("LLAMA_API_KEY").map_err(|_| Error::other("missing key"))?;
        require(secret.len() == 64 && secret.bytes().all(|b| b.is_ascii_hexdigit()))?;
        let dir = env::current_dir()?;
        let mut input = io::stdin().lock();
        let mut output = io::stdout().lock();
        let mut line = String::new();
        input.by_ref().take(65536).read_line(&mut line)?;
        let s: Launch = serde_json::from_str(&line)?;
        let child = launch(&s, &dir).map_err(|e| Error::other(format!("launch: {e}")))?;
        let sock = dir.join("state/inference.sock");
        windows::init_sockets()?;
        let start = Instant::now();
        while !sock.exists() && child.alive() && start.elapsed() < Duration::from_secs(30) {
            thread::sleep(Duration::from_millis(25));
        }
        if !sock.exists() || !child.alive() {
            return Err(Error::other(format!(
                "socket startup: {:?}",
                child.status()
            )));
        }
        writeln!(output, "{}", child.id())?;
        output.flush()?;
        loop {
            line.clear();
            if input.by_ref().take(8 << 20).read_line(&mut line)? == 0 {
                break;
            }
            require(line.ends_with('\n') && child.alive())?;
            let r: Request = serde_json::from_str(&line)?;
            require(allowed(&r, s.persistent))?;
            let method = if r.body.is_some() { "POST" } else { "GET" };
            let body = r.body.map(|b| b.get().to_owned()).unwrap_or_default();
            let mut stream = windows::connect(&sock)?;
            stream.set_read_timeout(Some(Duration::from_secs(120)))?;
            stream.set_write_timeout(Some(Duration::from_secs(30)))?;
            let auth = if r.anonymous {
                String::new()
            } else {
                format!("Authorization: Bearer {}\r\n", secret)
            };
            let request=format!("{} {} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",method,r.path,auth,body.len(),body);
            stream.write_all(request.as_bytes())?;
            let mut block = [0u8; 16384];
            let mut total = 0;
            let mut header = Vec::new();
            let mut expected = None;
            let mut chunked = false;
            let mut ending = Vec::new();
            loop {
                let n = stream.read(&mut block)?;
                if n == 0 {
                    break;
                }
                total += n;
                require(total <= 16 << 20)?;
                if !chunked && expected.is_none() && header.len() < 65536 {
                    header.extend_from_slice(&block[..n]);
                    if let Some(pos) = header.windows(4).position(|w| w == b"\r\n\r\n") {
                        let fields = String::from_utf8_lossy(&header[..pos]);
                        chunked = fields
                            .lines()
                            .any(|l| l.eq_ignore_ascii_case("transfer-encoding: chunked"));
                        if let Some(len) = fields.lines().find_map(|l| {
                            let (name, value) = l.split_once(':')?;
                            if !name.eq_ignore_ascii_case("content-length") {
                                return None;
                            }
                            value.trim().parse::<usize>().ok()
                        }) {
                            require(len <= 16 << 20)?;
                            expected = Some(pos + 4 + len);
                        }
                    }
                }
                writeln!(output, "{}", STANDARD.encode(&block[..n]))?;
                output.flush()?;
                if expected == Some(total) {
                    break;
                }
                if chunked {
                    ending.extend_from_slice(&block[..n]);
                    if ending.ends_with(b"\r\n0\r\n\r\n") {
                        break;
                    }
                    ending.drain(..ending.len().saturating_sub(6));
                }
            }
            writeln!(output, ".")?;
            output.flush()?;
        }
        Ok(())
    }
}
fn main() -> std::io::Result<()> {
    #[cfg(windows)]
    {
        managed::run()
    }
    #[cfg(not(windows))]
    {
        Err(std::io::Error::other("unsupported managed host"))
    }
}
