"""Log import, terminal/local-web review, loopback shadow proxy, and signed bundle export."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import threading
from uuid import uuid4
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, ProxyHandler as URLProxyHandler, Request, build_opener

import carryform_sources as sources
import carryform_tool as tool

BUNDLE_FORMAT = "carryform.diff-bundle/1"
BUNDLE_FILES = (
    "authority.json",
    "request.json",
    "cases.jsonl",
    "approved.jsonl",
    "examples.jsonl",
    "local.json",
    "replay.json",
    "handoff.json",
)
_SECRET_HEADERS = frozenset((
    "access_token", "refresh_token", "client_secret", "api_key", "aws_secret_access_key",
    "x-api-key", "authorization", "api-key", "cookie", "set-cookie", "proxy-authorization",
))
_SECRET_PATTERNS = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._~+/-]{12,}=*"),
    re.compile(r"(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|ya29\.[A-Za-z0-9._-]{10,}"),
    re.compile(r"(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{12,}"),
    re.compile(r"eyJ[\w-]+\.[\w-]+\.[\w-]+"),
    re.compile(r"(?i)(?:AccountKey|SharedAccessSignature|sig)=[^\s;&]+"),
)


def scrub_secrets(value):
    """Recursively scrub API keys and bearer tokens from captured payloads."""
    if isinstance(value, str):
        cleaned = value
        for pattern in _SECRET_PATTERNS:
            cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
        return cleaned
    if isinstance(value, list):
        return [scrub_secrets(item) for item in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in _SECRET_HEADERS:
                continue
            out[scrub_secrets(k)] = scrub_secrets(v)
        return out
    return value


def _detect_provider(req, resp):
    if isinstance(req, dict):
        if "modelId" in req and "toolConfig" in req:
            return "bedrock"
        if "contents" in req and "toolConfig" in req:
            return "vertex"
        if isinstance(req.get("tools"), list) and req["tools"]:
            first = req["tools"][0]
            if isinstance(first, dict) and "input_schema" in first:
                return "anthropic"
            if isinstance(first, dict) and first.get("type") == "function":
                return "openai"
    if isinstance(resp, dict):
        if "choices" in resp:
            return "openai"
        if "stop_reason" in resp:
            return "anthropic"
    return "anthropic"


def _normalize_export_record(raw, index):
    """Normalize Anthropic/OpenAI/LiteLLM/Helicone/Langfuse JSONL rows into (id, group, request, response, approved)."""
    if not isinstance(raw, dict):
        raise ValueError(f"row {index}: expected JSON object")
    req = raw.get("request") or raw.get("input") or raw.get("request_body") or raw.get("proxy_server_request")
    resp = raw.get("response") or raw.get("output") or raw.get("response_body")
    # Helicone / Langfuse wrapper support
    if isinstance(req, dict) and "body" in req and isinstance(req["body"], dict):
        req = req["body"]
    if isinstance(resp, dict) and "body" in resp and isinstance(resp["body"], dict):
        resp = resp["body"]
    if not isinstance(req, dict) or not isinstance(resp, dict):
        raise ValueError(f"row {index}: could not locate request and response objects")
    # Strip logging metadata keys from request before provider validation
    req = scrub_secrets(req)
    resp = scrub_secrets(resp)
    provider = _detect_provider(req, resp)
    allowed_req_keys = {
        "anthropic": {"model", "system", "tools", "tool_choice", "messages", "max_tokens", "temperature"},
        "openai": {"model", "messages", "tools", "tool_choice", "temperature", "max_tokens", "max_completion_tokens", "parallel_tool_calls"},
        "azure": {"model", "messages", "tools", "tool_choice", "temperature", "max_tokens", "max_completion_tokens", "parallel_tool_calls"},
        "bedrock": {"modelId", "messages", "system", "toolConfig", "inferenceConfig"},
        "vertex": {"systemInstruction", "contents", "tools", "toolConfig", "generationConfig"},
    }[provider]
    req = {k: v for k, v in req.items() if k in allowed_req_keys}
    source_id = raw.get("id") or raw.get("trace_id") or f"case-{index:04d}"
    uid = re.sub(r"[^A-Za-z0-9_.-]", "-", str(source_id))[:95]
    if not uid or not uid[0].isalnum():
        uid = f"c-{uid}"[:95]
    group = raw.get("group") or raw.get("session_id") or source_id
    group = re.sub(r"[^A-Za-z0-9_.-]", "-", str(group))[:95]
    if not group or not group[0].isalnum():
        group = f"g-{group}"[:95]
    approved = raw.get("approved")
    return provider, {"id": uid, "group": group, "request": req, "response": resp, "approved": approved}


def import_logs(source_path, dest_dir, *, owner, retain_days=30, provider_override=None, allow_embed=False):
    """Auto-detect and ingest saved API logs or request/response directory dumps into a workflow directory."""
    tool.check(isinstance(owner, str) and bool(owner.strip()), "provide --owner")
    tool.check(isinstance(retain_days, int) and 1 <= retain_days <= 3650, "retain_days must be between 1 and 3650")
    source_path = Path(source_path)
    dest_dir = Path(dest_dir)
    if dest_dir.exists():
        raise FileExistsError("destination workflow directory already exists")

    raw_rows = []
    if source_path.is_dir():
        req_files = sorted(source_path.glob("*request*.json"))
        if req_files:
            for rf in req_files:
                resp_name = rf.name.replace("request", "response")
                rsf = rf.with_name(resp_name)
                if rsf.is_file():
                    raw_rows.append({
                        "id": rf.stem.replace("request", "").strip("-_") or f"case-{len(raw_rows) + 1:04d}",
                        "request": tool.parse(rf.read_text(encoding="utf-8-sig")),
                        "response": tool.parse(rsf.read_text(encoding="utf-8-sig")),
                    })
        for jf in sorted(source_path.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    raw_rows.append(tool.parse(line))
    elif source_path.is_file():
        text = source_path.read_text(encoding="utf-8-sig").strip()
        if text.startswith("["):
            parsed = json.loads(text)
            tool.check(isinstance(parsed, list), "expected JSON array or JSONL")
            raw_rows.extend(parsed)
        else:
            for line in text.splitlines():
                if line.strip():
                    raw_rows.append(tool.parse(line))
    else:
        raise FileNotFoundError(str(source_path))

    tool.check(raw_rows, "no importable request/response rows found")

    detected_provider = None
    approved_cases = []
    pending_cases = []
    first_request = None
    contract = None

    ids, groups = set(), {}
    for idx, item in enumerate(raw_rows, 1):
        prov, rec = _normalize_export_record(item, idx)
        tool.check(rec["id"] not in ids, f"row {idx}: duplicate normalized case ID")
        ids.add(rec["id"])
        # Compare original labels on both sides, including the implicit case group.
        group = str(item.get("group") or item.get("session_id") or item.get("id")
                    or item.get("trace_id") or f"case-{idx:04d}")
        tool.check(groups.setdefault(rec["group"], group) == group, f"row {idx}: conflicting normalized group")
        prov = provider_override or prov
        detected_provider = detected_provider or prov
        tool.check(prov == detected_provider, "mixed providers in one import")
        task, text, _turns = sources.read_request_turns(prov, rec["request"])
        if contract is None:
            contract = task
            first_request = rec["request"]
        else:
            tool.check(tool.contract_tools(task) == tool.contract_tools(contract)
                       and task["system"] == contract["system"],
                       f"row {idx}: tool or system differs from first request")
        multi = tool.is_multi_tool(contract)
        expected_names = {t["name"] for t in tool.contract_tools(contract)} if multi else contract["tool"]["name"]
        _model, observed = sources.read_response(prov, rec["request"], rec["response"], expected_names)
        if rec["approved"] is not None:
            target = contract if multi else contract["tool"]
            tool.validate_fields(rec["approved"], target, text)
            approved_cases.append({
                "id": rec["id"], "group": rec["group"],
                "request": rec["request"], "response": rec["response"], "approved": rec["approved"],
            })
        else:
            pending_cases.append({
                "id": rec["id"], "group": rec["group"], "provider": prov,
                "input": text, "observed": observed,
                "request": rec["request"], "response": rec["response"],
            })

    dest_dir.mkdir(parents=True, exist_ok=False)
    authority = {
        "owner": owner.strip(),
        "uses": ["map", "fit", "run", "replay"] + (["embed"] if allow_embed else []),
        "retain_until": str(tool.today() + timedelta(days=retain_days)),
    }
    (dest_dir / "authority.json").write_text(json.dumps(authority, indent=2) + "\n", encoding="utf-8")
    (dest_dir / "request.json").write_text(json.dumps(first_request, indent=2) + "\n", encoding="utf-8")
    if approved_cases:
        (dest_dir / "cases.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in approved_cases), encoding="utf-8"
        )
    if pending_cases:
        (dest_dir / "pending.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in pending_cases), encoding="utf-8"
        )
    return {
        "status": "imported",
        "provider": detected_provider,
        "workflow_dir": str(dest_dir),
        "approved_cases": len(approved_cases),
        "pending_review": len(pending_cases),
        "retain_until": authority["retain_until"],
        "next": "review" if pending_cases else "map",
    }


def review_cases(root, *, input_fn=input, output_stream=None, save_examples=False, provider="anthropic"):
    """Interactive zero-dependency terminal reviewer that approves, edits, or skips pending cases."""
    out = output_stream or sys.stdout

    def ask(prompt):
        out.write(prompt)
        out.flush()
        return input_fn("").strip()

    root = Path(root)
    tool.authorize(root, "replay")
    pending_path = root / "pending.jsonl"
    if not pending_path.is_file():
        raise ValueError("missing pending.jsonl, run 'carryform-diff import' first")
    pending = [tool.parse(line) for line in pending_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    req = tool.parse((root / "request.json").read_text(encoding="utf-8-sig"))
    prov = pending[0].get("provider", provider) if pending else provider
    contract, _text, _turns = sources.read_request_turns(prov, req)
    target = contract if tool.is_multi_tool(contract) else contract["tool"]

    cases_path = root / "cases.jsonl"
    approved_path = root / "approved.jsonl"
    examples_path = root / "examples.jsonl"
    existing_cases = []
    if cases_path.is_file():
        existing_cases = [tool.parse(line) for line in cases_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    existing_ids = {row["id"] for row in existing_cases}

    approved_new = []
    if save_examples:
        tool.authorize(root, "embed")
    prev_ex = []
    if examples_path.is_file():
        prev_ex = [tool.parse(line) for line in examples_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    examples_new = []
    remaining = []
    skipped = 0

    for idx, row in enumerate(pending, 1):
        if row["id"] in existing_ids:
            continue
        out.write(f"\n[{idx}/{len(pending)}] Case {row['id']} (group: {row.get('group', row['id'])})\n")
        out.write(f"Input:\n{row['input']}\n")
        out.write(f"Hosted call: {json.dumps(row['observed'], indent=2)}\n")
        while True:
            choice = ask("Decision [a=approve, e=edit JSON, x=save as example, s=skip, q=quit]: ").strip().lower()
            if choice == "q":
                remaining.extend(pending[idx - 1:])
                break
            if choice == "s":
                skipped += 1
                remaining.append(row)
                break
            if choice in ("a", "x", "e"):
                try:
                    ans = tool.parse(ask("Enter approved JSON object: ")) if choice == "e" else row["observed"]
                    tool.validate_fields(ans, target, row["input"])
                except ValueError as exc:
                    out.write(f"Invalid JSON or schema error: {exc}\n")
                    continue
                if choice == "x" or save_examples:
                    tool.authorize(root, "embed")
                    if len(prev_ex) + len(examples_new) >= 8:
                        out.write("Eight examples already saved. Keeping this case pending.\n")
                        remaining.append(row)
                        break
                    examples_new.append({"text": row["input"], "approved": ans})
                if choice != "x":
                    approved_new.append({
                        "id": row["id"], "group": row.get("group", row["id"]),
                        "request": row["request"], "response": row["response"], "approved": ans,
                    })
                break
            out.write("Choose a, e, x, s, or q.\n")
        if choice == "q":
            break

    if approved_new:
        all_cases = existing_cases + approved_new
        cases_path.write_text("".join(json.dumps(r) + "\n" for r in all_cases), encoding="utf-8")
        approved_path.write_text(
            "".join(json.dumps({"id": r["id"], "fields": r["approved"]}) + "\n" for r in all_cases),
            encoding="utf-8",
        )
    if examples_new:
        combined = prev_ex + examples_new
        examples_path.write_text("".join(json.dumps(r) + "\n" for r in combined), encoding="utf-8")
    if remaining:
        pending_path.write_text("".join(json.dumps(r) + "\n" for r in remaining), encoding="utf-8")
    elif pending_path.is_file():
        pending_path.unlink()

    return {
        "status": "reviewed",
        "approved": len(approved_new),
        "examples_saved": len(examples_new),
        "skipped": skipped,
        "remaining": len(remaining),
    }


def _load_ed25519_signer(key_path):
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives import serialization
    except ImportError as exc:
        raise ValueError("install the optional 'sign' extra (cryptography) to sign bundles") from exc
    raw = Path(key_path).read_bytes()
    if b"BEGIN PRIVATE KEY" in raw:
        private = serialization.load_pem_private_key(raw, password=None)
        if not isinstance(private, Ed25519PrivateKey):
            raise ValueError("expected an Ed25519 private key")
        return private
    if len(raw) == 32:
        return Ed25519PrivateKey.from_private_bytes(raw)
    raise ValueError("provide a PEM Ed25519 private key or 32-byte raw seed")


def generate_signing_key(private_path):
    """Generate a local Ed25519 key pair for signing export bundles."""
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives import serialization
    except ImportError as exc:
        raise ValueError("install the optional 'sign' extra (cryptography) to generate keys") from exc
    private_path = Path(private_path)
    if private_path.exists():
        raise FileExistsError(str(private_path))
    private = Ed25519PrivateKey.generate()
    pub_raw = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    pem = private.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    private_path.parent.mkdir(parents=True, exist_ok=True)
    with open(
        private_path, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as key_file:
        key_file.write(pem)
    pub_path = private_path.with_suffix(".pub.hex")
    pub_path.write_text(pub_raw.hex() + "\n", encoding="utf-8")
    return {
        "private_key": str(private_path),
        "public_key": str(pub_path),
        "public_key_sha256": hashlib.sha256(pub_raw).hexdigest(),
    }


def export_bundle(root, output_path, *, sign_key=None):
    """Package workflow artifacts (excluding GGUF weights) into a deterministic carryform.diff-bundle/1 archive."""
    root = Path(root)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError("destination bundle already exists")
    authority = tool.authorize(root, "replay")

    files_meta = {}
    payloads = {}
    for name in BUNDLE_FILES:
        path = root / name
        if path.is_file():
            if name == "examples.jsonl":
                tool.authorize(root, "embed")
            data = path.read_bytes()
            if name == "local.json":
                recipe = tool.parse(data.decode("utf-8-sig")).get("recipe", {})
                if recipe.get("examples", True):
                    tool.authorize(root, "embed")
            files_meta[name] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
            payloads[name] = data

    tool.check("authority.json" in files_meta and "request.json" in files_meta,
               "bundle requires at least authority.json and request.json")

    manifest = {
        "format": BUNDLE_FORMAT,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "owner": authority["owner"],
        "retain_until": authority["retain_until"],
        "uses": authority["uses"],
        "weights_excluded": True,
        "production_approved": False,
        "signature_notice": "A signature proves bundle origin only, not data permission or release approval.",
        "files": files_meta,
    }
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical).hexdigest()
    envelope = {"manifest": manifest, "manifest_sha256": manifest_sha256, "signature": None}

    if sign_key is not None:
        from cryptography.hazmat.primitives import serialization
        private = _load_ed25519_signer(sign_key)
        pub_raw = private.public_key().public_bytes(
            encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
        )
        sig = private.sign(canonical)
        envelope["signature"] = {
            "algorithm": "Ed25519",
            "public_key_hex": pub_raw.hex(),
            "public_key_sha256": hashlib.sha256(pub_raw).hexdigest(),
            "signature_b64": base64.b64encode(sig).decode("ascii"),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output_path, "w:gz") as archive:
        manifest_bytes = (json.dumps(envelope, indent=2) + "\n").encode("utf-8")
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        info.mtime = 0
        info.mode = 0o644
        archive.addfile(info, io.BytesIO(manifest_bytes))
        for name in sorted(payloads):
            data = payloads[name]
            tinfo = tarfile.TarInfo(name=name)
            tinfo.size = len(data)
            tinfo.mtime = 0
            tinfo.mode = 0o644
            archive.addfile(tinfo, io.BytesIO(data))

    return {
        "format": BUNDLE_FORMAT,
        "bundle": str(output_path),
        "manifest_sha256": manifest_sha256,
        "signed": envelope["signature"] is not None,
        "public_key_sha256": envelope["signature"]["public_key_sha256"] if envelope["signature"] else None,
        "files": sorted(files_meta),
        "weights_excluded": True,
        "signature_notice": manifest["signature_notice"],
    }


MAX_RESPONSE = 16 << 20


def assembled_events(body):
    """Capture completed tool responses only. Redact after combining split arguments."""
    blocks = {}
    model = stop = None
    calls = {}
    complete = False
    for frame in body.decode("utf-8-sig").replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(s[5:].lstrip() for s in frame.splitlines() if s.startswith("data:"))
        if not data:
            continue
        if data == "[DONE]":
            complete = True
            break
        event = json.loads(data)
        kind = event.get("type")
        if kind == "message_start":
            model = event["message"]["model"]
        elif kind == "content_block_start":
            item = event["content_block"]
            if item["type"] == "tool_use":
                blocks[event["index"]] = (item, [])
        elif kind == "content_block_delta" and event["index"] in blocks:
            blocks[event["index"]][1].append(event["delta"]["partial_json"])
        elif kind == "message_delta":
            stop = event["delta"].get("stop_reason")
        elif kind == "message_stop":
            complete = True
        elif "choices" in event:
            model = event.get("model", model)
            for choice in event["choices"]:
                tool.check(choice["index"] == 0, "multiple streamed choices")
                stop = choice.get("finish_reason") or stop
                for item in choice["delta"].get("tool_calls", []):
                    parts = calls.setdefault(item["index"], {"id":"", "name":"", "arguments":[]})
                    parts["id"] += item.get("id", "")
                    parts["name"] += item["function"].get("name", "")
                    parts["arguments"].append(item["function"].get("arguments", ""))
    tool.check(complete and model and bool(blocks) != bool(calls), "incomplete tool stream")
    if blocks:
        tool.check(stop == "tool_use", "incomplete tool call")
        content = []
        for _, (item, chunks) in sorted(blocks.items()):
            if chunks:
                item["input"] = json.loads("".join(chunks))
            content.append(item)
        return dict(model=model, stop_reason=stop, content=content)
    tool.check(stop == "tool_calls", "incomplete tool call")
    tools = []
    for _, call in sorted(calls.items()):
        arguments = scrub_secrets(json.loads("".join(call["arguments"])))
        tools.append(dict(id=call["id"], type="function",
                          function=dict(name=call["name"], arguments=json.dumps(arguments))))
    return dict(model=model, choices=[dict(finish_reason=stop, message=dict(role="assistant", tool_calls=tools))])


def start_shadow_proxy(dest_dir, upstream, *, port=8787, owner="local-operator", retain_days=30, allow_embed=False):
    """Run a localhost-only (127.0.0.1) shadow-capture reverse proxy with automatic secret redaction."""
    parsed = urlparse(upstream)
    tool.check(parsed.scheme in ("http", "https") and bool(parsed.netloc), "provide a valid --upstream URL")
    tool.check(isinstance(owner, str) and owner.strip(), "provide --owner")
    tool.check(isinstance(retain_days, int) and 1 <= retain_days <= 3650, "invalid retention window")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    auth_file = dest_dir / "authority.json"
    if not auth_file.exists():
        auth_file.write_text(json.dumps({
            "owner": owner,
            "uses": ["map", "fit", "run", "replay"] + (["embed"] if allow_embed else []),
            "retain_until": str(tool.today() + timedelta(days=retain_days)),
        }, indent=2) + "\n", encoding="utf-8")
    capture_log = dest_dir / "captured.jsonl"
    tool.authorize(dest_dir, "map")
    capture_lock = threading.Lock()
    base_url = upstream.rstrip("/")

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None

    # Forward only to the configured endpoint. Never replay a credentialed POST.
    upstream_client = build_opener(URLProxyHandler({}), NoRedirect())

    class ProxyHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return None

        def do_POST(self):
            # BaseHTTPRequestHandler normalizes leading double slashes. Check the wire target too.
            target = self.requestline.split()[1]
            if (not target.startswith("/") or target.startswith("//") or "\\" in target
                    or "#" in target or any(ord(c) < 33 or ord(c) > 126 for c in target)):
                return self.send_error(400, "Invalid request target")
            lengths = self.headers.get_all("Content-Length", [])
            if "Transfer-Encoding" in self.headers or len(lengths) != 1:
                return self.send_error(400, "Expected a single Content-Length")
            try:
                if not re.fullmatch(r"[0-9]+", lengths[0]):
                    raise ValueError
                length = int(lengths[0])
            except ValueError:
                return self.send_error(400, "Invalid Content-Length")
            if length > 10 * 1024 * 1024:
                return self.send_error(413, "Payload Too Large")
            try:
                tool.authorize(dest_dir, "map")
            except (OSError, ValueError):
                return self.send_error(403, "Capture permission unavailable")
            raw_body = self.rfile.read(length)
            if len(raw_body) != length:
                return self.send_error(400, "Incomplete body")
            fwd_headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in ("host", "content-length", "connection", "proxy-authorization", "accept-encoding")
            }
            fwd_headers["Accept-Encoding"] = "identity"
            req = Request(base_url + self.path, data=raw_body, headers=fwd_headers, method="POST")
            streaming = False
            try:
                try:
                    response = upstream_client.open(req, timeout=120)
                except HTTPError as err:
                    response = err
                with response as resp:
                    status = resp.status
                    content_type = resp.headers.get("Content-Type", "application/json")
                    encoding = resp.headers.get("Content-Encoding")
                    streaming = content_type.partition(";")[0].strip().lower() == "text/event-stream"
                    if streaming:
                        self.send_response(status)
                        self.send_header("Content-Type", content_type)
                        self.send_header("X-Carryform-Capture", "pending")
                        self.send_header("Connection", "close")
                        if encoding:
                            self.send_header("Content-Encoding", encoding)
                        self.end_headers()
                        self.close_connection = True
                        resp_body = bytearray()
                        while chunk := resp.read1(65536):
                            if len(resp_body) + len(chunk) > MAX_RESPONSE:
                                return  # Terminate incomplete stream without logging partial evidence.
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            resp_body.extend(chunk)
                    else:
                        resp_body = resp.read(MAX_RESPONSE + 1)
                        if len(resp_body) > MAX_RESPONSE:
                            return self.send_error(502, "Response exceeds local limit. Check upstream before retry.")
            except (OSError, URLError):
                if not streaming:
                    self.send_error(502, "Upstream request failed. Check upstream before retry.")
                return

            try:
                req_json = scrub_secrets(json.loads(raw_body.decode("utf-8")))
                resp_json = scrub_secrets(assembled_events(resp_body) if streaming else json.loads(resp_body.decode("utf-8")))
                entry = {
                    "id": f"cap-{uuid4().hex}",
                    "path": scrub_secrets(self.path.partition("?")[0]),
                    "status": status,
                    "request": req_json,
                    "response": resp_json,
                }
            except (UnicodeError, ValueError, RecursionError, TypeError, KeyError, AttributeError):
                entry = None  # Forward non-JSON responses without storing their body.
            # Forward the actual result even if authority changed or logging failed.
            # An invented failure after a completed request can cause a duplicate retry.
            capture = "skipped"
            with capture_lock:
                try:
                    tool.authorize(dest_dir, "map")
                except (OSError, ValueError):
                    capture = "permission-denied"
                else:
                    if entry is not None:
                        try:
                            with capture_log.open("a", encoding="utf-8") as stream:
                                stream.write(json.dumps(entry) + "\n")
                            capture = "saved"
                        except (OSError, ValueError, RecursionError):
                            capture = "write-failed"

            if streaming:
                return
            # Preserve the original response status without passing a redirect
            # destination to clients that could automatically resend credentials.
            self.send_response(status)
            self.send_header("X-Carryform-Capture", capture)
            self.send_header("Content-Type", content_type)
            if encoding:
                self.send_header("Content-Encoding", encoding)
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

    # Strictly loopback-only: never bind 0.0.0.0
    server = ThreadingHTTPServer(("127.0.0.1", port), ProxyHandler)
    return server
