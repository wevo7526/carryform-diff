"""Saved API shapes and cost screening, without network or inference."""
import json
from pathlib import Path
import tempfile
import unittest

from carryform_sources import read_request, read_response
from carryform_tool import initialize, read_cases
from carryform_trials import screen, summarize


def examples():
    schema = {"type": "object", "properties": {"allow": {"type": "boolean"}}, "required": ["allow"]}
    name = "review"
    args = {"allow": False}
    fn = dict(name=name, parameters=schema)
    chat = dict(model="model-1", messages=[dict(role="user", content="check")],
                tools=[dict(type="function", function=fn)], tool_choice="required")
    call = dict(type="function", function=dict(name=name, arguments=json.dumps(args)))
    answer = dict(model="model-1", choices=[dict(finish_reason="tool_calls",
                  message=dict(role="assistant", tool_calls=[call]))])
    for provider in ("openai", "azure"):
        yield provider, chat, answer

    yield "bedrock", {
        "modelId": "model-1", "messages": [{"role": "user", "content": [{"text": "check"}]}],
        "toolConfig": {"tools": [{"toolSpec": {"name": name, "inputSchema": {"json": schema}}}],
                       "toolChoice": {"tool": {"name": name}}},
    }, {"stopReason": "tool_use", "output": {"message": {"role": "assistant", "content": [
        {"toolUse": {"name": name, "input": args, "toolUseId": "a"}}]}}}
    yield "vertex", {
        "contents": [{"role": "user", "parts": [{"text": "check"}]}],
        "tools": [{"functionDeclarations": [{**fn, "parameters": {**schema, "type": "OBJECT"}}]}],
        "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [name]}},
    }, {"modelVersion": "model-1", "candidates": [{"finishReason": "STOP", "content": {
        "role": "model", "parts": [{"functionCall": {"name": name, "args": args}}]}}]}


class Migration(unittest.TestCase):
    def test_providers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for provider, request, response in examples():
                with self.subTest(provider=provider):
                    task, text = read_request(provider, request)
                    self.assertEqual((task["tool"]["name"], text), ("review", "check"))
                    row = dict(id="c1", group="a", request=request, response=response, approved={"allow": True})
                    (root / "cases.jsonl").write_text(json.dumps(row), encoding="utf-8")
                    source, cases = read_cases(root, task, set(), provider)
                    self.assertEqual(source, "model-1")
                    self.assertEqual(cases["c1"], ("check", {"allow": False}, {"allow": True}, "a"))
                    with self.assertRaises(ValueError):
                        read_request(provider, dict(request, unexpected_data="extra"))
                    with self.assertRaises(ValueError):
                        read_response(provider, request, response, "different")

    def test_incomplete_calls(self):
        _, req, result = next(examples())
        result["choices"][0]["finish_reason"] = "length"
        with self.assertRaises(ValueError):
            read_response("openai", req, result, "review")
        with self.assertRaises(ValueError):
            read_request("openai", dict(req, tool_choice="auto"))

    def test_starters(self):
        with tempfile.TemporaryDirectory() as tmp:
            for workflow in ("incident", "planning", "coding", "strategy"):
                root = Path(tmp) / workflow
                initialize(root, workflow=workflow)
                task, _ = read_request("anthropic", json.loads((root / "request.json").read_text()))
                demos = {json.loads(s)["text"] for s in (root / "examples.jsonl").read_text().splitlines()}
                self.assertEqual(len(read_cases(root, task, demos)[1]), 3)

    def test_group_weights_and_limits(self):
        good = dict(group="a", failure=False, regression=False, elapsed_ms=2)
        bad = dict(group="b", failure=True, regression=True, elapsed_ms=7)
        draws = [good, good, good, bad, dict(good, group="b")]
        summary = summarize(draws)
        self.assertEqual(summary["failure_mean"], 0.25)
        self.assertEqual(summary["regression_risk"], 0.5)
        report = dict(workload_id="w", recipe_id="r", target="t", peak_mib=10, observations=draws)
        clean = dict(report, observations=[{**d, "failure": False, "regression": False} for d in draws])
        self.assertEqual(screen([(report, 1), (clean, 100)], 1, 0, 10, 10)["preferred_trial"], 2)
        self.assertIsNone(screen([(clean, 1)], 0, 0, 6, 10)["preferred_trial"])
        self.assertIsNone(screen([(clean, 1)], 0, 0, 8, 9)["preferred_trial"])
        with self.assertRaises(ValueError):
            screen([(report, 1), (dict(clean, workload_id="other"), 1)], 1, 1, 10, 10)
