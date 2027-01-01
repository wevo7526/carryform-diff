"""Tests for hardware profiles, richer schemas, multi-tool, multi-turn, import, review, reports, proxy, and bundles."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.client import HTTPConnection
import subprocess

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO
import json
from pathlib import Path
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen

import carryform_cpu as cpu
import carryform_diff as diff
import carryform_ingest as ingest
import carryform_sources as sources
import carryform_tool as tool


class ExtendedFeatures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def cli(self, *args, as_json=True):
        out, err = StringIO(), StringIO()
        argv = [str(a) for a in args] + (["--json"] if as_json else [])
        with redirect_stdout(out), redirect_stderr(err):
            code = diff.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_fast_comparator_exact_parity_and_bench(self):
        self.assertFalse(diff.same(True, 1))
        self.assertFalse(diff.same(1, 1.0))
        self.assertFalse(diff.same(-0.0, 0.0))
        self.assertTrue(diff.same(None, None))
        self.assertFalse(diff.same(diff.MISSING, None))
        self.assertTrue(diff.same({"b": [1, None], "a": True}, {"a": True, "b": [1, None]}))
        code, out, err = self.cli("bench", "--cases", 500, "--fields", 6)
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["total_fields"], 3000)
        self.assertGreater(data["fields_per_sec"], 1000)

    def test_kv_quantization_and_device_and_runtime_range(self):
        f16 = cpu.plan("olmo2-7b-q4", 16384, 8, context=4096, kv_type="f16")
        q8 = cpu.plan("olmo2-7b-q4", 16384, 8, context=4096, kv_type="q8")
        q4 = cpu.plan("olmo2-7b-q4", 16384, 8, context=4096, kv_type="q4")
        self.assertEqual(q8["kv_mib"], f16["kv_mib"] // 2)
        self.assertEqual(q4["kv_mib"], f16["kv_mib"] // 4)
        self.assertLess(q8["estimated_mib"], f16["estimated_mib"])

        self.assertFalse(cpu.runtime_compatible("0.3.19"))
        self.assertTrue(cpu.runtime_compatible(cpu.RUNTIME))
        self.assertFalse(cpu.runtime_compatible("0.3.38"))
        self.assertFalse(cpu.runtime_compatible("0.3.29"))
        self.assertNotIn('llama-cpp-python==', (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
        self.assertFalse(cpu.runtime_compatible("0.3.18"))
        self.assertFalse(cpu.runtime_compatible("0.4.0"))

        unverified = cpu.plan("llama31-8b-q4", 32768, 8, context=1024)
        self.assertFalse(unverified["verified_hash"])
        self.assertFalse(unverified["fits"])
        self.assertEqual(unverified["status"], "unverified_hash")
        with self.assertRaisesRegex(ValueError, "verified SHA-256"):
            cpu.fetch("llama31-8b-q4", self.tmp / "q.gguf")

    def test_rich_json_schema_validation_and_nullable_compare(self):
        schema_tool = {
            "name": "extract_claim",
            "description": "Extract structured risk claim.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "severity": {"type": "integer", "minimum": 1, "maximum": 5},
                    "amount": {"type": "number", "minimum": 0, "maximum": 1000000},
                    "incident_date": {"type": "string", "format": "date"},
                    "summary": {"type": "string", "maxLength": 120, "minLength": 3},
                    "owner_note": {"type": ["string", "null"], "maxLength": 80},
                    "tags": {"type": "array", "items": {"type": "string", "enum": ["pii", "outage", "billing"]}, "maxItems": 3},
                },
                "required": ["severity", "amount", "incident_date", "summary", "tags"],
                "additionalProperties": False,
            },
        }
        tool.validate_tool(schema_tool)
        valid = {
            "severity": 4, "amount": 1250.5, "incident_date": "2026-12-30",
            "summary": "Billing webhook timeout", "owner_note": None, "tags": ["billing", "outage"],
        }
        tool.validate_fields(valid, schema_tool, "text")
        with self.assertRaises(ValueError):
            tool.validate_fields({**valid, "severity": 9}, schema_tool, "text")
        with self.assertRaises(ValueError):
            tool.validate_fields({**valid, "incident_date": "not-a-date"}, schema_tool, "text")
        with self.assertRaises(ValueError):
            tool.validate_fields({**valid, "tags": ["unknown-tag"]}, schema_tool, "text")

        # Nullable field diffing: None != absent
        res = diff.compare({"c1": valid}, {"c1": valid}, {"c1": {k: v for k, v in valid.items() if k != "owner_note"}})
        self.assertEqual(res["counts"]["lost"], 1)
        self.assertEqual(res["changes"], [{"id": "c1", "field": "owner_note", "change": "lost"}])

    def test_multi_tool_routing_and_multi_turn_context(self):
        tools_def = [
            {
                "name": "refund_order",
                "input_schema": {
                    "type": "object",
                    "properties": {"amount": {"type": "integer", "minimum": 1, "maximum": 500}},
                    "required": ["amount"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "escalate_ticket",
                "input_schema": {
                    "type": "object",
                    "properties": {"queue": {"type": "string", "enum": ["security", "legal"]}},
                    "required": ["queue"],
                    "additionalProperties": False,
                },
            },
        ]
        anthropic_req = {
            "model": "claude-synthetic",
            "system": "Route support tickets.",
            "tools": tools_def,
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "Order 42 failed."},
                {"role": "assistant", "content": "What amount was charged?"},
                {"role": "user", "content": "It was 25 dollars."},
            ],
        }
        contract, text, turns = sources.read_request_turns("anthropic", anthropic_req)
        self.assertTrue(tool.is_multi_tool(contract))
        self.assertEqual(len(turns), 3)
        self.assertIn("[assistant]", text)
        schema = tool.output_schema(contract, text)
        self.assertIn("oneOf", schema)
        self.assertEqual(len(schema["oneOf"]), 2)

        resp = {
            "model": "claude-synthetic", "role": "assistant", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "refund_order", "input": {"amount": 25}}],
        }
        model, observed = sources.read_response("anthropic", anthropic_req, resp, {"refund_order", "escalate_ticket"})
        self.assertEqual(model, "claude-synthetic")
        self.assertEqual(observed, {"tool": "refund_order", "arguments": {"amount": 25}})
        tool.validate_fields(observed, contract, text)

        # Multi-tool diff catches wrong tool selection cleanly without crashing on mismatched arg keys
        wrong = {"tool": "escalate_ticket", "arguments": {"queue": "legal"}}
        res = diff.compare({"c1": observed}, {"c1": observed}, {"c1": wrong})
        self.assertEqual(res["counts"]["lost"], 2)

    def test_openai_compat_loopback_enforcement_and_mock_server(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            cpu.validate_loopback_endpoint("https://api.openai.com")

        class MockOpenAI(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return None

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({
                    "choices": [{"finish_reason":"stop", "message": {"content": json.dumps({"allow": True})}}]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = HTTPServer(("127.0.0.1", 0), MockOpenAI)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        engine = cpu.OpenAICompatEngine(f"http://127.0.0.1:{port}", "local-test-model", {"context": 1024})
        self.assertTrue(engine.unpinned_weights)
        msgs = engine.tokens("Return JSON.", "Check this.")
        raw, elapsed = engine.generate(msgs, {"type": "object", "properties": {"allow": {"type": "boolean"}}})
        self.assertEqual(json.loads(raw), {"allow": True})
        self.assertGreaterEqual(elapsed, 0)

    def test_incremental_generation_and_cancellation(self):
        engine = cpu.Engine()
        engine.context, engine.max_output_tokens = 512, 32
        engine.speculative_mode = "none"
        engine.alias = "pin"
        received = []
        frames = [dict(content="one", tokens_predicted=1),
                  dict(content=" two", tokens_predicted=3),
                  dict(content="", tokens_predicted=4, stop=True, stop_type="eos", model="pin")]
        engine._stream = lambda payload: iter(frames)
        callback = lambda s, n: received.append((s,n))
        self.assertEqual(engine.generate([1], on_token=callback)[0], "one two")
        self.assertEqual(received, [("one",1),(" two",3)])
        received.clear()
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            engine.generate([1], cancelled=lambda: bool(received), on_token=callback)
        self.assertEqual(received, [("one",1)])
        frames.pop()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            engine.generate([1])

    def test_nonstreaming_cancel_cannot_pass_as_normal_stop(self):
        engine = cpu.Engine()
        engine.context, engine.max_output_tokens = 512, 32
        engine.speculative_mode = "none"
        engine._stream = lambda payload: iter([dict(content="{", tokens_predicted=1)])
        flags = iter([False, True, False])
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            engine.generate([1], {}, cancelled=lambda: next(flags, False))

    def test_host_and_discrete_budgets(self):
        with patch.object(cpu, "detect_device", return_value=dict(device="cuda",vram_mib=8192)):
            plan = cpu.plan("olmo2-7b-q4", 3200, 4, device="cuda", gpu_layers=-1)
            self.assertTrue(plan["fits"])
            self.assertGreater(plan["estimated_vram_mib"], plan["estimated_mib"])
            too_big = cpu.plan("granite33-2b-q4", 3200, 4, device="cuda", gpu_layers=-1, context=131072)
            self.assertEqual(too_big["status"], "insufficient_vram")
        self.assertEqual(cpu.plan("granite33-2b-q4", 65536, 8, device="cpu")["context"],32768)

    def test_catalog_layouts(self):
        hybrid = cpu.plan("granite4-micro-q4", 32000, 4, context=32768, device="cpu")
        self.assertEqual(hybrid["kv_mib"],256)
        self.assertGreater(hybrid["recurrent_mib"],0)
        self.assertFalse(any(t.origin == "CN" for t in cpu.TARGETS.values()))
        for t in cpu.TARGETS.values():
            if t.verified_hash:
                self.assertRegex(t.sha256, r"^[a-f0-9]{64}$")
                self.assertRegex(t.revision, r"^[a-f0-9]{40}$")
        with self.assertRaises(ValueError):
            cpu.plan("olmo2-1b-q4", 100000, 4, context=8192)

    def test_nested_contract(self):
        child = dict(type="object",properties={"ok":{"type":"boolean"}},required=["ok"])
        ref = {"$ref":"#/$defs/child"}
        schema = {"type":"object","$defs":{"child":child},"properties":{
            "rows":dict(type="array",items=ref,maxItems=3,uniqueItems=True),"first":ref}}
        t = dict(name="example",input_schema=schema)
        tool.validate_tool(t)
        tool.validate_fields({"rows":[{"ok":True}],"first":{"ok":False}},t,"text")
        with self.assertRaises(ValueError):
            tool.validate_fields({"rows":[{"ok":1}],"first":{"ok":False}},t,"text")
        self.assertNotIn("$ref", str(tool.output_schema({"tool":t},"text")))
        schema["$defs"]["child"] = ref
        with self.assertRaises(ValueError):
            tool.validate_tool(t)

    def test_malformed_compat_usage(self):
        engine = cpu.OpenAICompatEngine("http://127.0.0.1:8000", "test", {})
        with patch.object(engine, "_post") as post:
            for body in (None, [], "bad", {}):
                post.return_value = body
                with self.assertRaisesRegex(RuntimeError, "malformed"):
                    engine.generate([], {})
            for usage in ([], "bad", {"completion_tokens": -1}, {"completion_tokens": True}, {"completion_tokens": 7}):
                post.return_value = {"choices":[{"finish_reason":"stop","message":{"content":"{}"}}], "usage":usage}
                self.assertEqual(engine.generate([], {})[0], "{}")
                self.assertEqual(engine.completion_tokens, 7 if usage == {"completion_tokens": 7} else None)

    def test_compat_incomplete_response_and_optional_schema(self):
        engine = cpu.OpenAICompatEngine("http://127.0.0.1:8000", "test", {})
        schema = {"type":"object", "properties":{"note":{"type":"string"}}, "additionalProperties":False}
        with patch.object(engine, "_post") as post:
            post.return_value = {"choices":[{"finish_reason":"length","message":{"content":"{}"}}]}
            with self.assertRaisesRegex(RuntimeError, "did not complete"):
                engine.generate([], schema)
            self.assertFalse(post.call_args.args[0]["response_format"]["json_schema"]["strict"])
            self.assertTrue(cpu._strict_compatible(dict(schema, required=["note"])))
            self.assertFalse(cpu._strict_compatible({"oneOf":[schema]}))

    def test_compat_error_does_not_retry_in_a_different_mode(self):
        engine = cpu.OpenAICompatEngine("http://127.0.0.1:8000", "test", {})
        with patch.object(engine, "_post", side_effect=RuntimeError("unavailable")) as post:
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                engine.generate([], {})
            post.assert_called_once()

    def test_import_review_report_and_export_bundle(self):
        # Build a Helicone/LiteLLM-style JSONL export with embedded API key to test scrubbing
        log_file = self.tmp / "claude_export.jsonl"
        schema = {
            "type": "object",
            "properties": {"allow": {"type": "boolean"}},
            "required": ["allow"],
            "additionalProperties": False,
        }
        req = {
            "model": "claude-synthetic",
            "system": "Check allowlist. x-api-key sk-ant-secretvalue1234567890",
            "tools": [{"name": "decide", "input_schema": schema}],
            "tool_choice": {"type": "tool", "name": "decide"},
            "messages": [{"role": "user", "content": "Allow verified admin."}],
        }
        resp = {
            "model": "claude-synthetic", "role": "assistant", "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "t1", "name": "decide", "input": {"allow": True}}],
        }
        log_file.write_text(
            json.dumps({"trace_id": "req-01", "request_body": {"body": req}, "response_body": {"body": resp}}) + "\n",
            encoding="utf-8",
        )

        self.assertEqual(ingest._detect_provider({"model":"claude-test","tools":[{"type":"function"}]}, {}), "openai")
        duplicate = self.tmp / "duplicate.jsonl"
        duplicate.write_text(log_file.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate normalized"):
            ingest.import_logs(duplicate, self.tmp / "duplicate", owner="ops")
        grouped = self.tmp / "sessions.json"
        row = json.loads(log_file.read_text())
        paired = [dict(row, id="source:1"), dict(row, id="other", session_id="source:1")]
        grouped.write_text(json.dumps(paired))
        info = ingest.import_logs(grouped, self.tmp / "same-session", owner="ops")
        self.assertEqual(info["pending_review"], 2)
        paired[1]["session_id"] = "source 1"
        grouped.write_text(json.dumps(paired))
        with self.assertRaisesRegex(ValueError, "conflicting normalized group"):
            ingest.import_logs(grouped, self.tmp / "different-session", owner="ops")

        wf = self.tmp / "imported_wf"
        code, out, err = self.cli("import", log_file, wf, "--owner", "ops-team", "--retain-days", 14)
        self.assertEqual(code, 0, err)
        info = json.loads(out)
        self.assertEqual(info["pending_review"], 1)
        self.assertNotIn("sk-ant-secretvalue", (wf / "request.json").read_text(encoding="utf-8"))
        self.assertIn("[REDACTED_SECRET]", (wf / "request.json").read_text(encoding="utf-8"))

        # Interactive review loop approves case
        answers = iter(["a"])
        rev = ingest.review_cases(wf, input_fn=lambda _p: next(answers), output_stream=StringIO())
        self.assertEqual(rev["approved"], 1)
        self.assertTrue((wf / "cases.jsonl").is_file())
        self.assertTrue((wf / "approved.jsonl").is_file())

        # Export bundle (unsigned) and verify manifest hashes + weight exclusion
        bundle_path = self.tmp / "workflow.tar.gz"
        code, out, err = self.cli("export-bundle", wf, "-o", bundle_path)
        self.assertEqual(code, 0, err)
        meta = json.loads(out)
        self.assertEqual(meta["format"], "carryform.diff-bundle/1")
        self.assertTrue(meta["weights_excluded"])
        with tarfile.open(bundle_path, "r:gz") as tar:
            names = tar.getnames()
            self.assertIn("manifest.json", names)
            self.assertIn("authority.json", names)
            self.assertIn("cases.jsonl", names)
            envelope = json.loads(tar.extractfile("manifest.json").read().decode("utf-8"))
            for fname, fmeta in envelope["manifest"]["files"].items():
                actual = sha256(tar.extractfile(fname).read()).hexdigest()
                self.assertEqual(actual, fmeta["sha256"])

        # Fit + replay with HTML and Markdown reports
        gguf = self.tmp / "sample.gguf"
        gguf.write_bytes(b"test")
        target = cpu.Target("Q4_K_M", 4, sha256(b"test").hexdigest())
        with (patch.dict(cpu.TARGETS, {"olmo2-1b-q4": target}),
              patch.object(cpu, "host", return_value=(4096, 4)),
              patch.object(cpu, "peak_mib", return_value=42.5),
              patch.object(cpu, "Engine") as eng_cls):
            eng = eng_cls.return_value
            eng.load_ms = 12
            eng.runtime_version = cpu.RUNTIME
            eng.device = "cpu"
            eng.gpu_layers = 0
            eng.tokens.return_value = [1, 2, 3]
            eng.generate.return_value = (json.dumps({"allow": False}), 15)
            code, _, err = self.cli("fit", wf, "olmo2-1b-q4", gguf, "--context", 1024)
            self.assertEqual(code, 0, err)
            html_out = self.tmp / "readiness.html"
            md_out = self.tmp / "readiness.md"
            code, text_out, err = self.cli(
                "replay", wf, "--save", "--html", html_out, "--md", md_out,
                "--monthly-calls", 50000, "--api-cost-per-1k", 12.0, "--local-monthly-cost", 150.0,
                as_json=False,
            )
            self.assertEqual(code, 1, err)
            self.assertIn("HOLD - local errors remain", text_out)
            self.assertIn("export-bundle", text_out)
            html_body = html_out.read_text(encoding="utf-8")
            md_body = md_out.read_text(encoding="utf-8")
            self.assertIn("#084732", html_body)
            self.assertIn("@media print", html_body)
            self.assertIn(".worksheet:not(:has(input:not(:placeholder-shown)))", html_body)
            self.assertIn("Carryform Local", html_body)
            self.assertIn("Carryform Local", md_body)
            self.assertIn("Weight SHA-256", html_body)
            self.assertIn(sha256(b"test").hexdigest(), html_body)
            self.assertIn("data:font/woff2", html_body)
            self.assertNotRegex(html_body, r"https?://")
            self.assertNotIn("\u2014", html_body)
            self.assertNotIn("\u2014", md_body)
            self.assertNotIn("https://cdn", html_body)
            self.assertIn("HOLD - local errors remain", md_body)
            self.assertIn("req-01", md_body)
            self.assertNotIn("Allow verified admin", html_body)  # redacted by default

    def test_review_authority_json_and_capacity(self):
        src = self.tmp / "src"
        self.cli("init", src)
        row = json.loads((src / "cases.jsonl").read_text().splitlines()[0])
        row.pop("approved")
        logs = self.tmp / "logs.jsonl"
        logs.write_text(json.dumps(row) + "\n")
        wf = self.tmp / "wf"
        ingest.import_logs(logs, wf, owner="test")
        self.assertNotIn("embed", tool.authorize(wf, "replay")["uses"])
        with self.assertRaisesRegex(ValueError, "authority"):
            ingest.review_cases(wf, input_fn=lambda _: "x", output_stream=StringIO())
        for name, content in (("examples.jsonl", "{}"), ("local.json", '{"recipe":{"examples":[{}]}}')):
            (wf / name).write_text(content)
            with self.assertRaisesRegex(ValueError, "authority"):
                ingest.export_bundle(wf, self.tmp / "bundle.tar.gz")
            (wf / name).unlink()

        wf = self.tmp / "permitted"
        self.assertEqual(self.cli("import", logs, wf, "--owner", "test", "--allow-embed")[0], 0)
        with patch("sys.stdin", StringIO("a\n")):
            code, out, err = self.cli("review", wf, "--save-examples")
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["approved"], 1)
        self.assertIn("Decision", err)
        self.assertEqual(json.loads((wf / "cases.jsonl").read_text())["id"], row["id"])
        self.assertEqual(json.loads((wf / "approved.jsonl").read_text())["fields"],
                         json.loads((wf / "examples.jsonl").read_text())["approved"])
        full = (wf / "examples.jsonl").read_text() * 8
        (wf / "examples.jsonl").write_text(full)
        pending = (self.tmp / "wf" / "pending.jsonl").read_text()
        (wf / "pending.jsonl").write_text(json.dumps(dict(json.loads(pending), id="extra")))
        msg = StringIO()
        result = ingest.review_cases(wf, input_fn=lambda _: "x", output_stream=msg)
        self.assertEqual(result["remaining"], 1)
        self.assertIn("pending", msg.getvalue())
        self.assertEqual((wf / "examples.jsonl").read_text(), full)
        self.assertEqual(json.loads((wf / "pending.jsonl").read_text())["id"], "extra")

    def test_forced_subset(self):
        from tests.test_migration import examples

        for provider, raw, _ in examples():
            req = deepcopy(raw)
            if provider in ("openai", "azure"):
                req["tool_choice"] = {"type": "function", "function": {"name": "review"}}
                req["tools"].append(dict(type="function", function=dict(req["tools"][0]["function"], name="other")))
            elif provider == "bedrock":
                fns = req["toolConfig"]["tools"]
                fns.append({"toolSpec": dict(fns[0]["toolSpec"], name="other")})
            else:
                fns = req["tools"][0]["functionDeclarations"]
                fns.append(dict(fns[0], name="other"))
            self.assertEqual(sources.read_request(provider, req)[0]["tool"]["name"], "review")
        wf = self.tmp / "wf"
        self.cli("init", wf)
        req = json.loads((wf / "request.json").read_text())
        req["tools"].append(dict(req["tools"][0], name="other"))
        self.assertEqual(sources.read_request("anthropic", req)[0]["tool"]["name"], req["tool_choice"]["name"])

    def test_ignore_local_inputs(self):
        root = Path(__file__).resolve().parents[1]
        if not (root / ".git").exists():
            self.skipTest("requires a git checkout")
        paths = ["claude-logs.jsonl", ".env.local", "sandbox/test.env"]
        result = subprocess.run(["git", "check-ignore", *paths], cwd=root, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.splitlines(), paths)

    def test_shadow_proxy_scrubs_secrets_on_loopback(self):
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return None

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/elsewhere")
                    self.end_headers()
                    return
                if self.headers.get("Accept-Encoding") != "identity":
                    return self.send_error(400)
                resp = json.dumps({"ok": True, "echo": "sk-ant-leakedtoken9999999999"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        up = HTTPServer(("127.0.0.1", 0), Upstream)
        up_thread = threading.Thread(target=up.serve_forever, daemon=True)
        up_thread.start()
        self.addCleanup(up.server_close)
        self.addCleanup(up.shutdown)

        cap_dir = self.tmp / "cap"
        proxy = ingest.start_shadow_proxy(cap_dir, f"http://127.0.0.1:{up.server_address[1]}", port=0)
        p_thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        p_thread.start()
        self.addCleanup(proxy.server_close)
        self.addCleanup(proxy.shutdown)

        req = Request(
            f"http://127.0.0.1:{proxy.server_address[1]}/v1/messages",
            data=json.dumps({"model": "claude-synthetic", "token": "sk-ant-api03-secretkey1234567890"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-api-key": "sk-ant-headersecret99999999"},
            method="POST",
        )
        with urlopen(req, timeout=5) as res:
            self.assertEqual(res.status, 200)
        logged = (cap_dir / "captured.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("sk-ant-api03", logged)
        self.assertNotIn("sk-ant-headersecret", logged)
        self.assertNotIn("sk-ant-leakedtoken", logged)
        self.assertIn("[REDACTED_SECRET]", logged)
        self.assertNotIn("embed", tool.authorize(cap_dir, "map")["uses"])

        def post(target, body=b"", lengths=None):
            conn = HTTPConnection(*proxy.server_address, timeout=10)
            try:
                conn.putrequest("POST", target, skip_accept_encoding=True)
                conn.putheader("Accept-Encoding", "gzip")
                for value in lengths or [str(len(body))]:
                    conn.putheader("Content-Length", value)
                conn.endheaders(body)
                with conn.getresponse() as response:
                    response.read()
                    return response.status
            finally:
                conn.close()

        for target in ("//example.invalid/test", "http://example.invalid/test", "relative", "/\\bad"):
            self.assertEqual(post(target), 400)
        for lengths in (["bad"], ["-1"], ["+3"], ["1", "2"]):
            self.assertEqual(post("/", lengths=lengths), 400)
        self.assertEqual(post("/", lengths=["10485761"]), 413)
        self.assertEqual(post("/redirect", b"{}"), 302)

        def capture(i):
            return post("/v1/messages?key=private", json.dumps({"index": i, "data": "a" * 24000}).encode())

        with ThreadPoolExecutor(6) as pool:
            self.assertEqual(list(pool.map(capture, range(24))), [200] * 24)
        lines = (cap_dir / "captured.jsonl").read_text().splitlines()
        data = [json.loads(line) for line in lines[1:]]
        self.assertTrue(all(row["path"] == "/v1/messages" for row in data))
        self.assertEqual(len({row["id"] for row in data}), 24)
        self.assertEqual(sorted(row["request"]["index"] for row in data), list(range(24)))
        with patch.object(tool, "authorize", side_effect=[{}, ValueError("expired")]):
            with urlopen(req, timeout=5) as res:
                self.assertEqual(res.status, 200)
                self.assertTrue(json.loads(res.read())["ok"])
                self.assertEqual(res.headers["X-Carryform-Capture"], "permission-denied")
        with patch.object(type(cap_dir), "open", side_effect=OSError("no space")), patch.object(tool, "authorize", return_value={}):
            with urlopen(req, timeout=5) as res:
                self.assertEqual(res.status, 200)
                self.assertTrue(json.loads(res.read())["ok"])
                self.assertEqual(res.headers["X-Carryform-Capture"], "write-failed")
        (cap_dir / "authority.json").write_text("{}")
        with patch("urllib.request.OpenerDirector.open") as upstream:
            self.assertEqual(post("/v1/messages", b"{}"), 403)
            upstream.assert_not_called()
        self.assertEqual(len((cap_dir / "captured.jsonl").read_text().splitlines()), len(lines))


if __name__ == "__main__":
    unittest.main()
