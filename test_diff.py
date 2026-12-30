import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import carryform_diff as diff


class CheckDiff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.files = [Path(tmp.name) / f"run{i}" for i in range(3)]
        self.write(*diff.demo())

    def write(self, *runs):
        for path, run in zip(self.files, runs):
            rows = [json.dumps({"id": k, "fields": v}) for k, v in run.items()]
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = diff.main([str(f) for f in self.files] + list(args))
        return code, out.getvalue(), err.getvalue()

    def test_flat_score_blocks_regression(self):
        code, text, _ = self.run_cli("--json")
        self.assertEqual(code, 1)
        report = json.loads(text)
        self.assertEqual(report["before"], report["after"])
        self.assertEqual(report["counts"], {"kept": 6, "lost": 1, "fixed": 1, "missed": 0})

    def test_only_gains(self):
        approved, before, _ = diff.demo()
        self.write(approved, before, dict(reversed(list(approved.items()))))
        self.assertEqual(self.run_cli()[0], 0)

    def test_existing_miss(self):
        approved, before, _ = diff.demo()
        self.write(approved, before, before)
        self.assertEqual(self.run_cli()[0], 0)
        self.assertEqual(self.run_cli("--strict")[0], 1)

    def test_missing_and_typed_values(self):
        expected = {"a": {"null": None, "bool": True, "list": [1, 2]}}
        self.write(expected, expected, {"a": {"bool": 1, "list": [2, 1]}})
        self.assertEqual(json.loads(self.run_cli("--json")[1])["counts"]["lost"], 3)

    def test_private_values(self):
        secret = {"a": {"text": "do-not-log"}}
        self.write(secret, secret, {"a": {}})
        for flag in ["--json", "--strict"]:
            code, output, err = self.run_cli(flag)
            self.assertEqual(code, 1)
            self.assertNotIn("do-not-log", output + err)

    def test_malformed(self):
        for bad in ["", "bad", '{"id":"x","fields":{"n":NaN}}',
                    '{"id":"x","id":"y","fields":{}}', '{"id":"\\u001b","fields":{}}']:
            self.files[0].write_text(bad, encoding="utf-8")
            self.assertEqual(self.run_cli()[0], 2)

    def test_duplicate_or_mismatched_cases(self):
        self.files[1].write_bytes(self.files[1].read_bytes() * 2)
        self.assertEqual(self.run_cli()[0], 2)
        self.files[1].write_text('{"id":"other","fields":{}}', encoding="utf-8")
        self.assertEqual(self.run_cli()[0], 2)

    def test_extra_field(self):
        expected = {"a": {"one": "x"}}
        self.write(expected, expected, {"a": {"one": "x", "two": "y"}})
        self.assertEqual(self.run_cli()[0], 2)


if __name__ == "__main__":
    unittest.main()
