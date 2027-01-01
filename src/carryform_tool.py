"""Tool contract, JSON Schema validation, multi-tool routing, and multi-turn prompt formatting."""
from datetime import date, datetime, timedelta, timezone
import json
import math
import re

from carryform_diff import NAME, encode, reject, unique

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$")
_SUPPORTED_FORMATS = frozenset(("date", "date-time"))
_SCALAR_KINDS = frozenset(("string", "boolean", "integer", "number", "array", "object"))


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
    return isinstance(value, str) and bool(value.strip()) and "<|" not in value and "\0" not in value


def _field_type(spec):
    """Return (primary_type, nullable) for a field schema."""
    raw = spec.get("type")
    nullable = bool(spec.get("nullable", False))
    if isinstance(raw, list):
        check(len(raw) == 2 and "null" in raw, "type array may only pair one JSON type with null")
        other = [t for t in raw if t != "null"]
        check(len(other) == 1 and other[0] in _SCALAR_KINDS, "unsupported nullable field type")
        return other[0], True
    check(raw in _SCALAR_KINDS, "use string, boolean, integer, number or bounded array")
    return raw, nullable


def _is_finite_num(value):
    return isinstance(value, (int, float)) and type(value) is not bool and math.isfinite(value)


def expanded(schema):
    """Resolve only local, nonrecursive definitions. Bound the expanded tree, not just source bytes."""
    check(isinstance(schema, dict), "expected object schema")
    definitions = schema.get("$defs", {})
    check(isinstance(definitions, dict) and len(definitions) <= 32
          and all(isinstance(k, str) and NAME.fullmatch(k) for k in definitions), "invalid definitions")
    remaining = 128

    def resolve(node, depth):
        nonlocal remaining
        remaining -= 1
        check(isinstance(node, dict) and depth <= 6 and remaining >= 0, "schema too deep or large")
        if "$ref" in node:
            ref = node["$ref"]
            check(len(node) == 1 and isinstance(ref, str) and ref.startswith("#/$defs/")
                  and ref[8:] in definitions, "unsupported schema reference")
            return resolve(definitions[ref[8:]], depth + 1)
        result = dict(node)
        if depth == 0:
            result.pop("$defs", None)
        if "properties" in node:
            props = node["properties"]
            check(isinstance(props, dict) and len(props) <= 16, "invalid properties")
            result["properties"] = {k:resolve(v, depth + 1) for k, v in props.items()}
            result.setdefault("additionalProperties", False)
        if "items" in node:
            result["items"] = resolve(node["items"], depth + 1)
        return result

    result = resolve(schema, 0)
    check(len(json.dumps(result)) <= 65536, "schema too large")
    return result


def validate_tool(tool):
    check(isinstance(tool, dict) and tool.keys() <= {"name", "description", "input_schema"}
          and isinstance(tool.get("name"), str) and NAME.fullmatch(tool["name"])
          and is_text(tool.get("description", "tool")), "invalid tool definition")
    schema = expanded(tool.get("input_schema"))
    _validate_object(schema)


def _validate_object(schema):
    check(isinstance(schema, dict) and schema.get("type") == "object"
          and schema.keys() <= {"type", "properties", "required", "additionalProperties"}
          and schema.get("additionalProperties", False) is False, "expected a closed object schema")
    fields = schema.get("properties")
    required = schema.get("required", [])
    check(isinstance(fields, dict) and 1 <= len(fields) <= 16 and isinstance(required, list)
          and all(isinstance(k, str) for k in required)
          and set(required) <= fields.keys() and len(set(required)) == len(required),
          "use 1 to 16 distinct fields with valid required names")
    for field, spec in fields.items():
        check(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", field) and isinstance(spec, dict)
              and is_text(spec.get("description", "field")), "invalid field or description")
        kind, _nullable = _field_type(spec)
        keys = spec.keys() - {"type", "description", "nullable"}
        if kind == "object":
            _validate_object({k:v for k,v in spec.items() if k != "description"})
        elif kind == "string":
            if "enum" in keys:
                check(keys == {"enum"}, "string enum cannot combine with other constraints")
                choices = spec["enum"]
                check(isinstance(choices, list) and 1 <= len(choices) <= 64
                      and all(is_text(c) and len(c) <= 96 for c in choices)
                      and len(set(choices)) == len(choices), "use distinct short string choices")
            else:
                check(keys <= {"maxLength", "minLength", "pattern", "format"} and bool(keys & {"maxLength", "pattern", "format"}),
                      "string fields require enum, maxLength, pattern or format")
                if "maxLength" in spec:
                    check(type(spec["maxLength"]) is int and 1 <= spec["maxLength"] <= 512,
                          "maxLength must be an integer between 1 and 512")
                if "minLength" in spec:
                    check(type(spec["minLength"]) is int and 0 <= spec["minLength"] <= spec.get("maxLength", 512),
                          "invalid minLength")
                if "pattern" in spec:
                    check(isinstance(spec["pattern"], str) and 1 <= len(spec["pattern"]) <= 200,
                          "invalid regex pattern")
                    try:
                        re.compile(spec["pattern"])
                    except re.error as exc:
                        raise ValueError("invalid regex pattern") from exc
                if "format" in spec:
                    check(spec["format"] in _SUPPORTED_FORMATS, "format must be date or date-time")
        elif kind == "boolean":
            check(not keys, "boolean fields accept no extra constraints")
        elif kind in ("integer", "number"):
            check(keys <= {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"},
                  "numeric fields only support minimum and maximum bounds")
            for bound in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
                if bound in spec:
                    val = spec[bound]
                    check(_is_finite_num(val) and (kind != "integer" or type(val) is int),
                          f"invalid {bound}")
            lo = spec.get("minimum", spec.get("exclusiveMinimum"))
            hi = spec.get("maximum", spec.get("exclusiveMaximum"))
            if lo is not None and hi is not None:
                check(lo <= hi, "minimum exceeds maximum")
        elif kind == "array":
            check("items" in spec and keys <= {"items", "minItems", "maxItems", "uniqueItems"},
                  "array fields require items and optional minItems/maxItems")
            items = spec["items"]
            check(isinstance(items, dict), "invalid array items schema")
            if field == "evidence" and items == {"type": "integer"}:
                pass
            else:
                item_keys = items.keys() - {"type", "description"}
                check(items.get("type") in ("string", "object"), "unsupported array items")
                if items["type"] == "object":
                    check("maxItems" in spec, "object arrays need maxItems")
                    _validate_object({k:v for k,v in items.items() if k != "description"})
                elif "enum" in item_keys:
                    check(item_keys == {"enum"}, "array enum items cannot combine with other constraints")
                    choices = items["enum"]
                    check(isinstance(choices, list) and 1 <= len(choices) <= 64
                          and all(is_text(c) and len(c) <= 96 for c in choices)
                          and len(set(choices)) == len(choices), "use distinct short string choices in array")
                else:
                    check(item_keys <= {"maxLength", "minLength", "pattern", "format"},
                          "unsupported array item constraints")
                if "maxItems" in spec:
                    check(type(spec["maxItems"]) is int and 1 <= spec["maxItems"] <= 32,
                          "maxItems must be between 1 and 32")
                if "minItems" in spec:
                    check(type(spec["minItems"]) is int and 0 <= spec["minItems"] <= spec.get("maxItems", 32),
                          "invalid minItems")


def validate_tools(tools):
    check(isinstance(tools, list) and 1 <= len(tools) <= 16, "use 1 to 16 tools")
    names = set()
    for t in tools:
        validate_tool(t)
        check(t["name"] not in names, "duplicate tool name")
        names.add(t["name"])


def is_multi_tool(contract):
    return "tools" in contract and isinstance(contract["tools"], list) and len(contract["tools"]) > 1


def contract_tools(contract):
    if is_multi_tool(contract):
        return contract["tools"]
    return [contract["tool"]]


def _extract_anthropic_text(content):
    if isinstance(content, str):
        check(is_text(content), "expected nonempty plain message text")
        return content
    check(isinstance(content, list) and len(content) >= 1
          and all(isinstance(b, dict) and b.keys() == {"type", "text"} and b["type"] == "text"
                  and is_text(b["text"]) for b in content),
          "expected plain text blocks")
    return "\n".join(b["text"] for b in content)


def _format_turns_text(turns):
    if len(turns) == 1:
        return turns[0][1]
    return "\n".join(f"[{role}] {body}" for role, body in turns)


def _validate_turns(turns):
    check(isinstance(turns, list) and 1 <= len(turns) <= 24, "expected 1 to 24 conversation turns")
    check(turns[-1][0] == "user", "conversation must end with a user message")
    for role, body in turns:
        check(role in ("user", "assistant") and is_text(body), "expected plain user or assistant text")
    return turns


def request_turns(request):
    """Parse an Anthropic Messages request and return (contract, text, turns)."""
    check(isinstance(request, dict) and request.keys() <= {
        "model", "system", "tools", "tool_choice", "messages", "max_tokens", "temperature",
    }, "unsupported request, use plain text turns with 1 to 16 forced tools")
    model = request.get("model")
    check(isinstance(model, str) and model.startswith("claude-") and NAME.fullmatch(model),
          "expected Claude model ID")
    tools = request.get("tools")
    validate_tools(tools)
    choice = request.get("tool_choice")
    if len(tools) == 1:
        tool = tools[0]
        check(choice in ({"type": "tool", "name": tool["name"]}, {"type": "any"}),
              "expected a forced tool call")
    else:
        allowed_choices = ({"type": "any"}, *({"type": "tool", "name": t["name"]} for t in tools))
        check(choice in allowed_choices, "expected tool_choice 'any' or a named tool")
    if choice["type"] == "tool":
        tools = [item for item in tools if item["name"] == choice["name"]]
    system = request.get("system", "")
    if isinstance(system, list):
        system = _extract_anthropic_text(system)
    check(system == "" or is_text(system), "use plain system text")
    messages = request.get("messages")
    check(isinstance(messages, list) and 1 <= len(messages) <= 24
          and all(isinstance(m, dict) and m.keys() == {"role", "content"} for m in messages),
          "expected 1 to 24 messages with role and content")
    turns = _validate_turns([(m["role"], _extract_anthropic_text(m["content"])) for m in messages])
    contract = {"system": system, "tool": tools[0]} if len(tools) == 1 else {"system": system, "tools": tools}
    return contract, _format_turns_text(turns), turns


def request_parts(request):
    contract, text, _turns = request_turns(request)
    return contract, text


def source_fields(response, name_or_names):
    check(isinstance(response, dict) and response.get("role") == "assistant"
          and response.get("stop_reason") == "tool_use", "incomplete Claude tool response")
    blocks = response.get("content")
    check(isinstance(blocks, list) and all(isinstance(b, dict)
          and b.get("type") in ("text", "tool_use") for b in blocks), "unexpected Claude block")
    calls = [b for b in blocks if b["type"] == "tool_use"]
    check(len(calls) == 1 and isinstance(calls[0].get("input"), dict),
          "expected one matching Claude tool input")
    call = calls[0]
    if isinstance(name_or_names, str):
        check(call.get("name") == name_or_names, "expected one matching Claude tool input")
        return call["input"]
    check(call.get("name") in name_or_names, "selected tool outside declared tools")
    return {"tool": call["name"], "arguments": call["input"]}


def _validate_scalar(key, value, spec, text):
    kind, nullable = _field_type(spec)
    if value is None:
        check(nullable, f"{key} cannot be null")
        return
    if kind == "object":
        validate_fields(value, {"input_schema":spec}, text)
    elif kind == "boolean":
        check(type(value) is bool, f"expected boolean for {key}")
    elif kind == "string":
        check(isinstance(value, str), f"expected string for {key}")
        if "enum" in spec:
            check(value in spec["enum"], f"value outside enum for {key}")
        else:
            if "minLength" in spec:
                check(len(value) >= spec["minLength"], f"{key} shorter than minLength")
            if "maxLength" in spec:
                check(len(value) <= spec["maxLength"], f"{key} exceeds maxLength")
            if "pattern" in spec:
                check(re.search(spec["pattern"], value) is not None, f"{key} does not match pattern")
            if spec.get("format") == "date":
                check(_DATE_RE.fullmatch(value) is not None, f"{key} must be YYYY-MM-DD")
                date.fromisoformat(value)
            elif spec.get("format") == "date-time":
                check(_DATETIME_RE.fullmatch(value) is not None, f"{key} must be ISO-8601 date-time")
    elif kind == "integer":
        check(type(value) is int, f"expected integer for {key}")
        if "minimum" in spec:
            check(value >= spec["minimum"], f"{key} below minimum")
        if "maximum" in spec:
            check(value <= spec["maximum"], f"{key} above maximum")
        if "exclusiveMinimum" in spec:
            check(value > spec["exclusiveMinimum"], f"{key} at or below exclusiveMinimum")
        if "exclusiveMaximum" in spec:
            check(value < spec["exclusiveMaximum"], f"{key} at or above exclusiveMaximum")
    elif kind == "number":
        check(_is_finite_num(value), f"expected finite number for {key}")
        if "minimum" in spec:
            check(value >= spec["minimum"], f"{key} below minimum")
        if "maximum" in spec:
            check(value <= spec["maximum"], f"{key} above maximum")
        if "exclusiveMinimum" in spec:
            check(value > spec["exclusiveMinimum"], f"{key} at or below exclusiveMinimum")
        if "exclusiveMaximum" in spec:
            check(value < spec["exclusiveMaximum"], f"{key} at or above exclusiveMaximum")
    elif kind == "array":
        items = spec["items"]
        if key == "evidence" and items == {"type": "integer"}:
            lines = text.splitlines()
            check(isinstance(value, list) and all(type(i) is int and 1 <= i <= len(lines)
                  and lines[i - 1].strip() for i in value) and len(set(value)) == len(value),
                  "invalid evidence line number")
        else:
            check(isinstance(value, list), f"expected array for {key}")
            if "minItems" in spec:
                check(len(value) >= spec["minItems"], f"{key} has too few items")
            if "maxItems" in spec:
                check(len(value) <= spec["maxItems"], f"{key} exceeds maxItems")
            for item in value:
                _validate_scalar(f"{key}[]", item, items, text)
            if spec.get("uniqueItems"):
                check(len({json.dumps(v,sort_keys=True) for v in value}) == len(value), f"duplicate items in {key}")


def validate_fields(fields, tool_or_contract, text, cite=None):
    if isinstance(tool_or_contract, dict) and "tools" in tool_or_contract:
        check(isinstance(fields, dict) and fields.keys() == {"tool", "arguments"},
              "multi-tool output requires 'tool' and 'arguments'")
        by_name = {t["name"]: t for t in tool_or_contract["tools"]}
        name = fields["tool"]
        check(name in by_name, f"unknown tool {name!r}")
        validate_fields(fields["arguments"], by_name[name], text, cite)
        return
    tool = tool_or_contract["tool"] if "tool" in tool_or_contract and "input_schema" not in tool_or_contract else tool_or_contract
    schema = expanded(tool["input_schema"])
    props = schema["properties"]
    required = set(schema.get("required", list(props)))
    check(isinstance(fields, dict) and required <= fields.keys() <= props.keys(),
          "missing or extra field")
    for key, value in fields.items():
        _validate_scalar(key, value, props[key], text)
    if cite:
        check(cite in fields and "evidence" in fields, "citation rule requires cited field and evidence")
        check(len(fields["evidence"]) == int(fields[cite] != "unknown"),
              "expected one citation for a known value, none for unknown")


def _normalize_schema_for_grammar(schema):
    """Translate nullable: true into standard JSON Schema union type for the local decoder."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k == "nullable":
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _normalize_schema_for_grammar(pv) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _normalize_schema_for_grammar(v)
        else:
            out[k] = v
    if schema.get("nullable") is True and isinstance(out.get("type"), str):
        out["type"] = [out["type"], "null"]
    if out.get("format") == "date" and "pattern" not in out:
        out = {k: v for k, v in out.items() if k != "format"}
        out["pattern"] = r"^\d{4}-\d{2}-\d{2}$"
    elif out.get("format") == "date-time" and "pattern" not in out:
        out = {k: v for k, v in out.items() if k != "format"}
        out["pattern"] = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"
    return out


def output_schema(task, text):
    """Compile the tool contract (including optional citation rule or multi-tool routing) to JSON Schema."""
    if is_multi_tool(task):
        branches = []
        for t in task["tools"]:
            branches.append({
                "type": "object",
                "properties": {
                    "tool": {"const": t["name"]},
                    "arguments": _normalize_schema_for_grammar(expanded(t["input_schema"])),
                },
                "required": ["tool", "arguments"],
                "additionalProperties": False,
            })
        return {"oneOf": branches}
    schema = _normalize_schema_for_grammar(expanded(task["tool"]["input_schema"]))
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
    if cite == "recovery" and task["tool"].get("name") == "record_incident":
        system, definition, *_ = incident()
        if task.get("system") == system and task["tool"] == definition:
            from carryform_incident import recovery
            status = recovery(text.splitlines())
            if status:
                value, line = status
                fields = dict(schema["properties"], recovery={"const": value},
                              evidence={"const": [line] if line else []})
                return dict(schema, properties=fields)
    branches = []
    for unknown in (True, False):
        fields = dict(schema["properties"])
        fields[cite] = {"enum": [v for v in choices if (v == "unknown") == unknown]}
        fields["evidence"] = ({"const": []} if unknown else
                              {"type": "array", "minItems": 1, "maxItems": 1, "items": {"enum": numbers}})
        branches.append(dict(schema, properties=fields))
    return {"oneOf": branches}


def _describe_field(key, spec, required_set):
    kind, nullable = _field_type(spec)
    if kind == "object" or kind == "array" and spec["items"].get("type") == "object":
        desc = json.dumps(spec, separators=(",", ":"))
    elif kind == "boolean":
        desc = "true or false"
    elif kind == "string":
        if "enum" in spec:
            desc = " | ".join(spec["enum"])
        else:
            parts = ["string"]
            if "format" in spec:
                parts.append(spec["format"])
            if "maxLength" in spec:
                parts.append(f"max {spec['maxLength']} chars")
            desc = ", ".join(parts)
    elif kind in ("integer", "number"):
        parts = [kind]
        if "minimum" in spec:
            parts.append(f">= {spec['minimum']}")
        if "maximum" in spec:
            parts.append(f"<= {spec['maximum']}")
        desc = " ".join(parts)
    elif kind == "array":
        if key == "evidence" and spec["items"] == {"type": "integer"}:
            desc = "array of 1-based line numbers"
        elif "enum" in spec["items"]:
            desc = "array of [" + " | ".join(spec["items"]["enum"]) + "]"
        else:
            desc = "array of strings"
        if "maxItems" in spec:
            desc += f", max {spec['maxItems']}"
    else:
        desc = kind
    if nullable:
        desc += " | null"
    if key not in required_set:
        desc += " (optional)"
    return desc


def prompt(contract, examples):
    if is_multi_tool(contract):
        lines = [
            contract["system"],
            'Return only a JSON object {"tool": "<name>", "arguments": {...}} choosing one tool:',
        ]
        for t in contract["tools"]:
            lines.append(f"Tool {t['name']}: {t.get('description', '')}")
            req = set(t["input_schema"].get("required", []))
            for key, spec in expanded(t["input_schema"])["properties"].items():
                lines.append(f"  - {key} ({_describe_field(key, spec, req)}) {spec.get('description', '')}")
        for example in examples:
            lines.append("Input: " + example["text"])
            lines.append("Output: " + json.dumps(example["approved"]))
        return "\n".join(lines)
    tool = contract["tool"]
    req = set(tool["input_schema"].get("required", list(tool["input_schema"]["properties"])))
    lines = [contract["system"], tool.get("description", ""),
             f"Return only the JSON arguments for {tool['name']}. Required fields:"]
    for key, spec in expanded(tool["input_schema"])["properties"].items():
        lines.append(f"- {key} ({_describe_field(key, spec, req)}) {spec.get('description', '')}")
    for example in examples:
        lines.append("Input: " + example["text"])
        lines.append("Output: " + json.dumps(example["approved"]))
    return "\n".join(lines)


def validate_examples(examples, contract):
    check(isinstance(examples, list) and len(examples) <= 8, "use at most eight examples")
    seen = set()
    target = contract if is_multi_tool(contract) else contract["tool"]
    for example in examples:
        check(isinstance(example, dict) and example.keys() == {"text", "approved"}
              and is_text(example["text"]), "expected example text and approved fields")
        text = example["text"]
        check(text.strip() not in seen, "duplicate example")
        seen.add(text.strip())
        validate_fields(example["approved"], target, text, contract.get("cite"))
    return seen


def read_cases(root, contract, excluded, provider="anthropic"):
    from carryform_sources import read_request_turns, read_response

    cases = {}
    repeats = {}
    source = None
    multi = is_multi_tool(contract)
    expected_names = {t["name"] for t in contract_tools(contract)} if multi else contract["tool"]["name"]
    target = contract if multi else contract["tool"]

    with (root / "cases.jsonl").open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = parse(line)
                check(isinstance(row, dict) and row.keys() - {"group"} == {"id", "request", "response", "approved"},
                      "expected id, request, response, approved and optional group")
                uid = row["id"]
                check(isinstance(uid, str) and NAME.fullmatch(uid) and uid not in cases, "invalid or repeated ID")
                group = row.get("group", uid)
                check(isinstance(group, str) and NAME.fullmatch(group), "invalid group")
                task, text, turns = read_request_turns(provider, row["request"])
                check(contract_tools(task) == contract_tools(contract) and task["system"] == contract["system"],
                      "tool or system changed since fit")
                check(text.strip() not in excluded, "replay input appears in fit examples")
                check(repeats.setdefault(text.strip(), group) == group,
                      "place repeated inputs in the same group")
                model, observed = read_response(provider, row["request"], row["response"], expected_names)
                check(model == (source or model), "use one matching source model revision")
                source = model
                if multi:
                    check(isinstance(observed, dict) and observed.keys() == {"tool", "arguments"},
                          "unexpected multi-tool source response")
                else:
                    check(observed.keys() <= task["tool"]["input_schema"]["properties"].keys(),
                          "unexpected source field")
                validate_fields(row["approved"], target, text, contract.get("cite"))
                if len(turns) > 1:
                    cases[uid] = (text, observed, row["approved"], group, turns)
                else:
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
