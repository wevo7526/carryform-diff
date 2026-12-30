"""A deliberately small subset of the Anthropic Messages tool contract."""
import json
import re
from datetime import date, datetime, timedelta, timezone

from carryform_diff import NAME, encode, reject, unique


def parse(text):
    try:
        value = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
        encode(value)
        return value
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid JSON, non-finite number or duplicate key") from exc


def today():
    return datetime.now(timezone.utc).date()


def authorize(root, operation):
    record = parse((root / "authority.json").read_text(encoding="utf-8-sig"))
    try:
        allowed = record["uses"]
        valid = (isinstance(record["owner"], str) and record["owner"].strip()
                 and isinstance(allowed, list) and operation in allowed
                 and date.fromisoformat(record["retain_until"]) >= today())
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError("authority missing, expired or excludes this operation")
    return record


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def is_text(value):
    return isinstance(value, str) and value.strip() and "<|" not in value and "\0" not in value


def validate_tool(tool):
    check(isinstance(tool, dict) and tool.keys() <= {"name", "description", "input_schema"}
          and isinstance(tool.get("name"), str) and NAME.fullmatch(tool["name"])
          and is_text(tool.get("description", "tool")), "invalid tool definition")
    schema = tool.get("input_schema")
    check(isinstance(schema, dict) and schema.get("type") == "object"
          and schema.keys() <= {"type", "properties", "required", "additionalProperties"}
          and schema.get("additionalProperties", False) is False, "expected a closed object schema")
    fields = schema.get("properties")
    required = schema.get("required")
    check(isinstance(fields, dict) and 1 <= len(fields) <= 12 and isinstance(required, list)
          and all(isinstance(k, str) for k in required)
          and fields.keys() == set(required) and len(fields) == len(required),
          "use 1 to 12 distinct required fields")
    for field, spec in fields.items():
        check(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", field) and isinstance(spec, dict)
              and is_text(spec.get("description", "field")), "invalid field or description")
        kind = spec.get("type")
        keys = spec.keys() - {"type", "description"}
        if kind == "string" and keys == {"enum"}:
            choices = spec["enum"]
            check(isinstance(choices, list) and 1 <= len(choices) <= 64
                  and all(is_text(c) and len(c) <= 96 for c in choices)
                  and len(set(choices)) == len(choices), "use distinct short string choices")
        elif kind == "array" and field == "evidence":
            check(keys == {"items"} and spec["items"] == {"type": "integer"},
                  "evidence must be an array of line numbers")
        else:
            check(kind == "boolean" and not keys, "use string enums, booleans or evidence")


def request_parts(request):
    check(isinstance(request, dict) and request.keys() <= {
        "model", "system", "tools", "tool_choice", "messages", "max_tokens", "temperature",
    }, "unsupported request, use a single text turn with one tool")
    model = request.get("model")
    check(isinstance(model, str) and model.startswith("claude-") and NAME.fullmatch(model),
          "expected Claude model ID")
    tools = request.get("tools")
    check(isinstance(tools, list) and len(tools) == 1, "expected one tool")
    tool = tools[0]
    validate_tool(tool)
    check(request.get("tool_choice") in ({"type": "tool", "name": tool["name"]}, {"type": "any"}),
          "expected a forced tool call")
    system = request.get("system", "")
    check(system == "" or is_text(system), "use plain system text")
    messages = request.get("messages")
    check(isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict)
          and messages[0].keys() == {"role", "content"} and messages[0]["role"] == "user",
          "expected one user message")
    text = messages[0]["content"]
    if isinstance(text, list) and len(text) == 1 and isinstance(text[0], dict):
        check(text[0].keys() == {"type", "text"} and text[0]["type"] == "text",
              "expected one text block")
        text = text[0]["text"]
    check(is_text(text), "expected nonempty plain user text")
    return {"system": system, "tool": tool}, text


def source_fields(response, name):
    check(isinstance(response, dict) and response.get("role") == "assistant"
          and response.get("stop_reason") == "tool_use", "incomplete Claude tool response")
    blocks = response.get("content")
    check(isinstance(blocks, list) and all(isinstance(b, dict)
          and b.get("type") in ("text", "tool_use") for b in blocks), "unexpected Claude block")
    calls = [b for b in blocks if b["type"] == "tool_use"]
    check(len(calls) == 1 and calls[0].get("name") == name
          and isinstance(calls[0].get("input"), dict), "expected one matching Claude tool input")
    return calls[0]["input"]


def validate_fields(fields, tool, text, cite=None):
    props = tool["input_schema"]["properties"]
    check(isinstance(fields, dict) and fields.keys() == props.keys(), "missing or extra field")
    for key, spec in props.items():
        value = fields[key]
        if spec["type"] == "boolean":
            check(type(value) is bool, "expected boolean")
        elif spec["type"] == "string":
            check(value in spec["enum"], "value outside enum")
        else:
            lines = text.splitlines()
            check(isinstance(value, list) and all(type(i) is int and 1 <= i <= len(lines)
                  and lines[i-1].strip() for i in value) and len(set(value)) == len(value),
                  "invalid evidence line number")
    if cite:
        check(len(fields["evidence"]) == int(fields[cite] != "unknown"),
              "expected one citation for a known value, none for unknown")


def output_schema(task, text):
    """Compile an explicit citation rule into two disjoint sets of allowed arguments."""
    schema = task["tool"]["input_schema"]
    cite = task.get("cite")
    if not cite:
        return schema
    check(cite in schema["properties"] and "evidence" in schema["properties"]
          and schema["properties"]["evidence"]["type"] == "array",
          "citation rule requires a field and an evidence array")
    choices = schema["properties"][cite].get("enum", [])
    check("unknown" in choices and len(choices) > 1, "cited enum must include unknown and a known value")
    numbers = [i for i, line in enumerate(text.splitlines(), 1) if line.strip()]
    check(1 <= len(numbers) <= 256, "cite requires 1 to 256 nonblank lines")
    branches = []
    for unknown in (True, False):
        fields = dict(schema["properties"])
        fields[cite] = {"enum": [v for v in choices if (v == "unknown") == unknown]}
        fields["evidence"] = ({"const": []} if unknown else
                              {"type": "array", "minItems": 1, "maxItems": 1, "items": {"enum": numbers}})
        branches.append(dict(schema, properties=fields))
    return {"oneOf": branches}


def prompt(contract, examples):
    tool = contract["tool"]
    lines = [contract["system"], tool.get("description", ""),
             f"Return only the JSON arguments for {tool['name']}. Required fields:"]
    for key, spec in tool["input_schema"]["properties"].items():
        options = {"boolean": "true or false", "array": "array of 1-based line numbers"}
        kind = options.get(spec["type"]) or " | ".join(spec["enum"])
        lines.append(f"- {key} ({kind}) {spec.get('description', '')}")
    for example in examples:
        lines.append("Input: " + example["text"])
        lines.append("Output: " + json.dumps(example["approved"]))
    return "\n".join(lines)


def validate_examples(examples, contract):
    check(isinstance(examples, list) and len(examples) <= 8, "use at most eight examples")
    seen = set()
    for example in examples:
        check(isinstance(example, dict) and example.keys() == {"text", "approved"}
              and is_text(example["text"]), "expected example text and approved fields")
        text = example["text"]
        check(text.strip() not in seen, "duplicate example")
        seen.add(text.strip())
        validate_fields(example["approved"], contract["tool"], text, contract.get("cite"))
    return seen


def read_cases(root, contract, excluded, provider="anthropic"):
    from carryform_sources import read_request, read_response

    cases = {}
    repeats = {}
    source = None
    with (root / "cases.jsonl").open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            try:
                row = parse(line)
                check(isinstance(row, dict) and row.keys() - {"group"} == {"id", "request", "response", "approved"},
                      "expected id, request, response, approved and optional group")
                uid = row["id"]
                check(isinstance(uid, str) and NAME.fullmatch(uid) and uid not in cases, "invalid or repeated ID")
                group = row.get("group", uid)
                check(isinstance(group, str) and NAME.fullmatch(group), "invalid group")
                task, text = read_request(provider, row["request"])
                check(task["tool"] == contract["tool"] and task["system"] == contract["system"],
                      "tool or system changed since fit")
                check(text.strip() not in excluded, "replay input appears in fit examples")
                check(repeats.setdefault(text.strip(), group) == group,
                      "place repeated inputs in the same group")
                model, observed = read_response(provider, row["request"], row["response"], task["tool"]["name"])
                check(model == (source or model), "use one matching source model revision")
                source = model
                check(observed.keys() <= task["tool"]["input_schema"]["properties"].keys(),
                      "unexpected source field")
                validate_fields(row["approved"], task["tool"], text, contract.get("cite"))
                cases[uid] = (text, observed, row["approved"], group)
            except ValueError as exc:
                raise ValueError(f"cases.jsonl line {n}: {exc}") from exc
    check(cases, "no replay cases")
    return source, cases


def initialize(root, blank=False, workflow="incident"):
    from carryform_starters import starter

    root.mkdir(parents=True, exist_ok=False)
    if blank:
        draft = dict(owner="", uses=[], retain_until="")
        (root / "authority.json").write_text(json.dumps(draft, indent=2) + "\n", encoding="utf-8")
        return {"status": "created blank workflow, record authority before adding inputs"}
    authority = {"owner": "fictional-example", "uses": ["map", "fit", "embed", "run", "replay"],
                 "retain_until": str(today() + timedelta(days=30))}
    system, tool, approved, reviews, new_text = incident() if workflow == "incident" else starter(workflow)
    request = {"model": "claude-synthetic", "max_tokens": 256, "system": system,
               "tools": [tool], "tool_choice": {"type": "tool", "name": tool["name"]}}
    rows = []
    for uid, text, expected, observed in reviews:
        call = {"type": "tool_use", "id": "toolu_example", "name": tool["name"], "input": observed}
        rows.append({"id": uid, "approved": expected,
                     "request": {**request, "messages": [{"role": "user", "content": text}]},
                     "response": {"role": "assistant", "model": request["model"],
                                  "stop_reason": "tool_use", "content": [call]}})
    for filename, value in (("authority.json", authority), ("request.json", rows[0]["request"])):
        (root / filename).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    for filename, values in (("examples.jsonl", approved), ("cases.jsonl", rows)):
        (root / filename).write_text("".join(json.dumps(r) + "\n" for r in values), encoding="utf-8")
    (root / "new.txt").write_text(new_text, encoding="utf-8")
    return {"status": "created fictional workflow", "workflow": workflow, "cases": len(rows), "next": "map"}


def incident():
    fields = {
        "component": {"type": "string", "enum": ["maps", "alerts", "unknown"]},
        "scope": {"type": "string", "enum": ["one", "many", "unknown"],
                  "description": "Number of customers affected."},
        "recovery": {"type": "string", "enum": ["unknown", "confirmed", "denied"],
                     "description": "Production recovery. Use unknown without a production update."},
        "evidence": {"type": "array", "items": {"type": "integer"},
                     "description": "Cite the recovery update only. Use [] for unknown."},
    }
    tool = {"name": "record_incident", "description": "Extract the incident facts.",
            "input_schema": {"type": "object", "properties": fields, "required": list(fields),
                             "additionalProperties": False}}
    system = ("Classify the incident. Staging is a test environment. A successful test tells us nothing "
              "about production recovery. Use denied when production still fails and confirmed when "
              "production is working again.")
    examples = [
        ("no-update", "1. Maps failed for one customer.\n2. A staging test passed.", "maps", "one", "unknown"),
        ("still-down", "1. Maps failed for one customer.\n2. Production still fails.", "maps", "one", "denied"),
        ("restored", "1. Alerts failed for many customers.\n2. Production works again.", "alerts", "many", "confirmed"),
    ]
    rows = []
    for uid, text, component, scope, recovery in examples:
        approved = dict(component=component, scope=scope, recovery=recovery,
                        evidence=[] if recovery == "unknown" else [2])
        observed = dict(approved)
        if uid == "restored":
            observed["scope"] = "one"  # Deliberately wrong fictional baseline.
        rows.append((uid, text, approved, observed))
    demos = [
        ("1. Many customers lost access to Alerts.\n2. Tests succeeded on the staging server.",
         "alerts", "many", "unknown", []),
        ("1. One customer cannot use Maps.\n2. The production service has recovered and Maps now works.",
         "maps", "one", "confirmed", [2]),
        ("1. Many customers cannot receive Alerts.\n2. The customer says production is still down.",
         "alerts", "many", "denied", [2]),
        ("1. One customer lost Alerts.\n2. The team is still investigating.",
         "alerts", "one", "unknown", []),
    ]
    approved = [{"text": text, "approved": dict(component=c, scope=s, recovery=r, evidence=e)}
                for text, c, s, r, e in demos]
    return system, tool, approved, rows, "1. Alerts failed for one customer.\n2. Production still fails."
