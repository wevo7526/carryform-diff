"""Entirely invented documents for the standalone export checker."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from carryform_brain_export import main, validate


def fixture(change=None):
    project, rule, signal = "a" * 64, "b" * 64, "c" * 64
    when = "2026-02-01T02:00:00+00:00"
    profile = dict(
        repo=project,
        owner="example",
        operations=["capture", "review", "preview"],
        agents={},
        expires_on="2099-01-01",
    )
    common = dict(id=rule, repo=project, status="active", type="rule")
    tables = {
        "entries": [dict(common, agent="codex", rule="Keep the test local.")],
        "signals": [
            dict(id=signal, repo=project, entry=rule, timestamp=when, agent="codex", excerpt="Local.")
        ],
        "sources": [dict(entry=rule, signal=signal)],
        "nodes": [dict(common, label="Keep the test local.")],
        "edges": [],
        "ontology_types": [],
        "corrections": [],
    }
    if change:
        change(tables)
    payload = {
        f"{name}.jsonl": b"".join(json.dumps(r).encode() + b"\n" for r in rows)
        for name, rows in tables.items()
    }
    payload["profiles.json"] = json.dumps(profile).encode()
    manifest = dict(
        format="carryform.brain-export/1",
        repo=project,
        created=when,
        schema=13,
        expires_on=profile["expires_on"],
        audit_sequence=1,
        audit_head="e" * 64,
        sha256={name: sha256(data).hexdigest() for name, data in payload.items()},
    )
    result = io.BytesIO()
    with ZipFile(result, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in payload.items():
            archive.writestr(name, data)
    return result.getvalue()


class ExportTests(unittest.TestCase):
    def test_digest(self):
        data = fixture()
        self.assertTrue(validate(data, sha256(data).hexdigest())["digest_matched"])
        self.assertFalse(validate(data)["digest_matched"])
        with self.assertRaises(ValueError):
            validate(data, "f" * 64)

    def test_inconsistent_but_rehashed(self):
        for change in (
            lambda t: t["sources"].clear(),
            lambda t: t["signals"][0].update(repo="0" * 64),
            lambda t: t["nodes"][0].update(status="retired"),
            lambda t: t["edges"].append(
                {"id": "1" * 64, "type": "example", "src": "2" * 64, "scope": "repo"}
            ),
            lambda t: t["entries"].extend(t["entries"][:]),
            lambda t: t["corrections"].append({"line": "brain", "format": "unknown"}),
        ):
            with self.assertRaises(ValueError):
                validate(fixture(change))

    def test_cli_redacts_contents(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.zip"
            path.write_bytes(fixture())
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                self.assertEqual(main([str(path)]), 0)
                self.assertEqual(json.loads(output.getvalue())["counts"]["entries"], 1)
                path.write_bytes(b"invalid test input")
                self.assertEqual(main([str(path)]), 1)
            self.assertNotIn("Keep the test local.", output.getvalue())
            self.assertNotIn(str(path), output.getvalue())
