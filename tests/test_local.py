"""Offline contract checks. The fake engine supplies outputs, never model evidence."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import carryform_cpu as cpu
import carryform_diff as diff


class LocalWorkflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "work"
        self.model = self.root.parent / "sample.gguf"
        self.model.write_bytes(b"test")
        self.key = "olmo2-1b-q4"
        target = cpu.Target("Q4_K_M", 4, sha256(b"test").hexdigest())
        for mock in (patch.dict(cpu.TARGETS, {self.key: target}),
                     patch.object(cpu, "host", return_value=(4096, 2)),
                     patch.object(cpu, "peak_mib", return_value=10)):
            mock.start()
            self.addCleanup(mock.stop)
        engine = patch.object(cpu, "Engine")
        self.engine = engine.start().return_value
        self.addCleanup(engine.stop)
        self.engine.load_ms = 5
        self.engine.tokens.return_value = [1]
        self.assertEqual(self.cli("init", self.root)[0], 0)
        self.rows = [json.loads(s) for s in (self.root / "cases.jsonl").read_text().splitlines()]

    def cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stderr(err), redirect_stdout(out):
            code = diff.main([str(arg) for arg in args] + ["--json"])
        return code, out.getvalue(), err.getvalue()

    def fit(self):
        code, _, err = self.cli("fit", self.root, self.key, self.model, "--examples", "--cite", "recovery")
        self.assertEqual(code, 0, err)

    def test_auto_fit_uses_installed_cpu_and_measures_before_close(self):
        def measure(engine):
            engine.close.assert_not_called()
            return 73
        with patch.object(cpu, "detect_device", return_value=dict(device="cuda", vram_mib=8192)), \
                patch.object(cpu, "peak_mib", side_effect=measure):
            code, out, err = self.cli("fit", self.root, self.key, self.model)
            self.assertEqual(code, 0, err)
            result = json.loads(out)
            self.assertEqual((result["device"], result["gpu_layers"], result["peak_mib"]), ("cpu", 0, 73))
            self.engine.close.assert_called_once()

    def test_plan_display_distinguishes_vram(self):
        import carryform_local as local
        with patch.object(cpu, "detect_device", return_value=dict(device="cuda", vram_mib=1)):
            plan = cpu.plan(self.key, 8192, 4, device="cuda", gpu_layers=-1)
        self.assertEqual(plan["status"], "insufficient_vram")
        for view in (plan, {"candidates": [plan]}):
            out = StringIO()
            with redirect_stdout(out):
                local.display("plan", view)
            self.assertIn("insufficient VRAM", out.getvalue())

    def test_gpu_requirement_is_preserved(self):
        with patch.object(cpu, "detect_device", return_value=dict(device="cuda", vram_mib=4096, accelerator="test")):
            self.assertEqual(self.cli("fit", self.root, self.key, self.model, "--device", "cuda")[0], 0)
            import carryform_local as local
            import carryform_tool as tool
            local.reopen(self.root, tool.authorize(self.root, "replay"))
            self.assertEqual(cpu.Engine.call_args.args[1]["device_requested"], "cuda")
            with self.assertRaisesRegex(ValueError, "offload"):
                cpu.plan(self.key, 4096, 2, device="cuda", gpu_layers=0)

    def test_zero_layer_auto_fit_records_cpu_and_reopens(self):
        import carryform_local as local
        import carryform_tool as tool
        for gpu in ("metal", "cuda"):
            with patch.object(cpu, "detect_device", return_value=dict(device=gpu, vram_mib=4096)):
                profile = cpu.plan(self.key, 4096, 2, device="auto", gpu_layers=0)
                self.assertEqual((profile["device"], profile["gpu_layers"]), ("cpu", 0))
        with patch.object(cpu, "detect_device", return_value=dict(device="metal", vram_mib=4096)):
            self.assertEqual(self.cli("fit", self.root, self.key, self.model, "--gpu-layers", 0)[0], 0)
            authority = tool.authorize(self.root, "replay")
            _, recipe, _, _ = local.reopen(self.root, authority)
            self.assertEqual(recipe["device"], "cpu")
            recipe["device"] = "metal"
            (self.root / "local.json").write_text(json.dumps({"id":local.fingerprint(recipe), "recipe":recipe}))
            local.reopen(self.root, authority)
            self.assertEqual(cpu.Engine.call_args.args[1]["device_requested"], "cpu")
            with self.assertRaisesRegex(ValueError, "offload"):
                local.reopen(self.root, authority, device_override="metal")

    def test_compat_budgets(self):
        args = ("fit", self.root, self.key, "--backend", "openai-compat", "--endpoint",
                "http://127.0.0.1:8000", "--model-name", "test")
        for limit in (15, 4097):
            self.assertIn("16 and 4096", self.cli(*args, "--max-output-tokens", limit)[2])
        self.assertIn("exceeds", self.cli(*args, "--context", 512, "--max-output-tokens", 500)[2])
        self.assertFalse((self.root / "local.json").exists())
        self.assertEqual(self.cli(*args, "--context", 4096)[0], 0)

    def test_catalog_without_weights(self):
        code, out, err = self.cli("plan", "--context", 1024, "--budget-mib", 2000)
        self.assertEqual(code, 0, err)
        rows = json.loads(out)["candidates"]
        self.assertEqual([r["target"] for r in rows], list(cpu.TARGETS))
        self.assertEqual([r["fits"] for r in rows], [True] + [False] * (len(cpu.TARGETS) - 1))
        self.assertEqual({r["target"] for r in rows if r["verified_hash"]},
                         {"olmo2-1b-q4","olmo2-1b-q8","olmo2-7b-q4","granite33-2b-q4","olmo3-7b-q4",
                          "granite33-8b-q4","granite4-micro-q4","granite4-tiny-q4","granite4-small-q4",
                          "gpt-oss-120b-mxfp4"})
        cpu.host.assert_called_once()
        self.assertEqual(self.cli("plan", "--budget-mib", 1)[0], 2)
        self.engine.generate.assert_not_called()

    def test_group_assignment_for_identical_inputs(self):
        row = self.rows[0]
        path = self.root / "cases.jsonl"
        def pair(group):
            path.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, id="other", group=group)))
            return self.cli("map", self.root, "--cases")
        self.assertIn("same group", pair("unrelated")[2])
        self.assertEqual(json.loads(pair(row.get("group", row["id"]))[1])["groups"], 1)

    def test_trial_binding_and_cost(self):
        self.fit()
        self.engine.generate.side_effect = [(json.dumps(r["approved"]), 1) for r in self.rows]
        self.assertEqual(self.cli("replay", self.root, "--save")[0], 0)
        limits = ("--max-failure", 0, "--max-regression", 0, "--max-ms", 10000, "--max-peak-mib", 100)
        trial = "--trial", self.root, 150
        code, out, err = self.cli("optimize", *trial, *limits)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["trials"][0]["cents_per_accepted"], 50)
        self.assertIn("duplicate replay", self.cli("optimize", *trial, *trial, *limits)[2])
        path = self.root / "replay.json"
        report = json.loads(path.read_text())
        draw = report["report"]["observations"][0]
        self.assertEqual((draw["seed"], draw["status"], draw["tokens"]), (42, "valid", None))
        report["report"]["peak_mib"] += 1
        path.write_text(json.dumps(report))
        self.assertIn("changed replay", self.cli("optimize", *trial, *limits)[2])
        self.assertEqual(self.engine.generate.call_count, 3)

    def test_capacity_and_pins(self):
        self.assertEqual(cpu.plan(self.key, 2000, 2)["context"], 2048)
        self.assertFalse(cpu.plan(self.key, 2000, 2, context=4096)["fits"])
        self.assertFalse(cpu.plan(self.key, 8000, 2, budget=10)["fits"])
        self.fit()
        self.model.write_bytes(b"xxxx")
        self.assertIn("SHA-256", self.cli("replay", self.root)[2])
        self.model.unlink()
        self.assertIn("missing", self.cli("replay", self.root)[2])
        self.engine.generate.assert_not_called()

    def test_handoff_has_no_source_or_permissions(self):
        self.fit()
        code, body, err = self.cli("handoff", self.root)
        self.assertEqual(code, 0, err)
        record = json.loads(body)
        self.assertFalse(record["production_approved"])
        self.assertEqual(record, json.loads((self.root / "handoff.json").read_text()))
        self.assertFalse({"owner","model","examples","contract","uses"} & record.keys())
        self.assertEqual(self.cli("handoff", self.root)[0], 2)
        self.model.write_bytes(b"oops")
        self.assertIn("SHA-256", self.cli("handoff", self.root)[2])
        self.engine.generate.assert_not_called()

    def test_replay_uses_reviews_and_no_source_answers_in_prompt(self):
        self.fit()
        self.engine.generate.side_effect = [(json.dumps(r["approved"]), 1) for r in self.rows]
        code, out, _ = self.cli("replay", self.root)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["counts"]["fixed"], 1)
        self.assertEqual(self.engine.generate.call_count, 3)
        self.assertNotIn("claude-synthetic", str(self.engine.tokens.call_args_list))
        self.assertNotIn("customer.", out)
        self.assertNotIn("confirmed", out)
        self.engine.generate.side_effect = [
            (json.dumps(r["response"]["content"][0]["input"]), 1) for r in self.rows]
        code, out, _ = self.cli("replay", self.root)
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["counts"]["missed"], 1)

    def test_no_source_needed_and_invalid_citations_stop(self):
        self.fit()
        for name in ("cases.jsonl", "request.json", "examples.jsonl"):
            (self.root / name).unlink()
        fields = self.rows[1]["approved"]
        self.engine.generate.return_value = json.dumps(fields), 2
        self.assertEqual(self.cli("run", self.root, self.root / "new.txt")[0], 0)
        for invalid in ([3], [], [True], [1, 1]):
            self.engine.generate.return_value = json.dumps(dict(fields, evidence=invalid)), 2
            self.assertEqual(self.cli("run", self.root, self.root / "new.txt")[0], 3)
        self.engine.generate.return_value = "bad-output", 2
        self.assertEqual(self.cli("run", self.root, self.root / "new.txt")[0], 3)

    def test_expired_or_changed_authority(self):
        self.fit()
        record = self.root / "authority.json"
        authority = json.loads(record.read_text())
        for change in (dict(retain_until="2000-01-01"), dict(uses=["fit"]), dict(owner="different")):
            record.write_text(json.dumps({**authority, **change}))
            self.assertEqual(self.cli("replay", self.root)[0], 2)
        self.engine.generate.assert_not_called()

    def test_no_leakage_or_partial_scoring(self):
        self.fit()
        row = self.rows[1]
        for key, value in (
            ("response", dict(row["response"], stop_reason="max_tokens")),
            ("request", dict(row["request"], tools=[])),
            ("request", dict(row["request"], system="changed instructions")),
            ("request", dict(row["request"], messages=[{"role": "user", "content":
                json.loads((self.root / "examples.jsonl").read_text().splitlines()[0])["text"]}])),
            ("approved", dict(row["approved"], evidence=[99])),
        ):
            (self.root / "cases.jsonl").write_text(json.dumps({**row, key: value}))
            self.assertEqual(self.cli("replay", self.root)[0], 2)
        self.engine.generate.assert_not_called()

    def test_fetch_verifies_before_exposing_file(self):
        path = self.root / "download.gguf"
        with patch("urllib.request.urlopen", return_value=BytesIO(b"xxxx")):
            self.assertEqual(self.cli("fetch", self.key, path)[0], 2)
        self.assertFalse(path.exists())
        with patch("urllib.request.urlopen", return_value=BytesIO(b"test")) as download:
            self.assertEqual(self.cli("fetch", self.key, path)[0], 0)
            self.assertEqual(self.cli("fetch", self.key, path)[0], 0)
            download.assert_called_once()
        self.assertEqual(path.read_bytes(), b"test")
