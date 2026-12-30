"""Offline adapters for saved single-turn or multi-turn forced function calls."""
import re

from carryform_tool import (
    _format_turns_text,
    _validate_turns,
    check,
    is_text,
    parse,
    request_turns,
    source_fields,
    validate_tools,
)


PROVIDERS = ("anthropic", "openai", "azure", "bedrock", "vertex")


def one(items):
    check(isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict),
          "expected exactly one object")
    return items[0]


def text_block(items):
    check(isinstance(items, list) and len(items) >= 1
          and all(isinstance(b, dict) and b.keys() == {"text"} and is_text(b["text"]) for b in items),
          "expected plain text")
    return "\n".join(b["text"] for b in items)


def identifier(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value),
          "expected a model identifier, omit resource paths and account IDs")
    return value


def _chat_content(content):
    if isinstance(content, str):
        check(is_text(content), "expected plain message text")
        return content
    check(isinstance(content, list) and len(content) >= 1
          and all(isinstance(p, dict) and p.get("type") == "text" and is_text(p.get("text")) for p in content),
          "expected plain text content")
    return "\n".join(p["text"] for p in content)


def chat(request):
    check(request.keys() <= {"model", "messages", "tools", "tool_choice", "temperature",
                             "max_tokens", "max_completion_tokens", "parallel_tool_calls"},
          "unsupported Chat Completions request")
    identifier(request["model"])
    messages = request["messages"]
    check(isinstance(messages, list) and 1 <= len(messages) <= 25
          and all(isinstance(m, dict) and m.keys() == {"role", "content"} for m in messages),
          "expected 1 to 25 chat messages")
    system = ""
    start = 0
    if messages[0]["role"] in ("system", "developer"):
        system = _chat_content(messages[0]["content"])
        start = 1
    turns = _validate_turns([(m["role"], _chat_content(m["content"])) for m in messages[start:]])
    raw_tools = request["tools"]
    check(isinstance(raw_tools, list) and 1 <= len(raw_tools) <= 16, "expected 1 to 16 functions")
    fns = []
    for call in raw_tools:
        check(isinstance(call, dict) and call.keys() == {"type", "function"} and call["type"] == "function",
              "expected function")
        fn = call["function"]
        check(isinstance(fn, dict) and fn.keys() <= {"name", "parameters", "description", "strict"},
              "unsupported function")
        fns.append((fn, fn["parameters"]))
    choice = request["tool_choice"]
    allowed = ("required", *({"type": "function", "function": {"name": fn["name"]}} for fn, _ in fns))
    check(choice in allowed, "expected required or named function tool_choice")
    if choice != "required":
        fns = [pair for pair in fns if pair[0]["name"] == choice["function"]["name"]]
    return system, turns, fns


def bedrock(request):
    check(request.keys() <= {"modelId", "messages", "system", "toolConfig", "inferenceConfig"},
          "unsupported Converse request")
    identifier(request["modelId"])
    messages = request["messages"]
    check(isinstance(messages, list) and 1 <= len(messages) <= 24, "expected 1 to 24 Converse messages")
    turns = _validate_turns([(m["role"], text_block(m["content"])) for m in messages])
    system = text_block(request["system"]) if "system" in request else ""
    config = request["toolConfig"]
    raw_tools = config["tools"]
    check(isinstance(raw_tools, list) and 1 <= len(raw_tools) <= 16, "expected 1 to 16 Converse tools")
    fns = [(entry["toolSpec"], entry["toolSpec"]["inputSchema"]["json"]) for entry in raw_tools]
    allowed = ({"any": {}}, *({"tool": {"name": fn["name"]}} for fn, _ in fns))
    check(config["toolChoice"] in allowed, "expected a forced Converse tool")
    if "tool" in config["toolChoice"]:
        fns = [pair for pair in fns if pair[0]["name"] == config["toolChoice"]["tool"]["name"]]
    return system, turns, fns


def vertex_schema(schema):
    result = dict(schema)
    if isinstance(schema.get("type"), str):
        result["type"] = schema["type"].lower()
    elif isinstance(schema.get("type"), list):
        result["type"] = [t.lower() for t in schema["type"]]
    if "properties" in schema:
        result["properties"] = {k: vertex_schema(v) for k, v in schema["properties"].items()}
    if "items" in schema:
        result["items"] = vertex_schema(schema["items"])
    return result


def vertex(request):
    check(request.keys() <= {"systemInstruction", "contents", "tools", "toolConfig", "generationConfig"},
          "unsupported generateContent request")
    contents = request["contents"]
    check(isinstance(contents, list) and 1 <= len(contents) <= 24, "expected 1 to 24 Gemini contents")
    turns = []
    for entry in contents:
        raw_role = entry.get("role", "user")
        check(raw_role in ("user", "model"), "unexpected Gemini role")
        role = "assistant" if raw_role == "model" else "user"
        turns.append((role, text_block(entry["parts"])))
    _validate_turns(turns)
    system = text_block(request["systemInstruction"]["parts"]) if "systemInstruction" in request else ""
    decls = one(request["tools"])["functionDeclarations"]
    check(isinstance(decls, list) and 1 <= len(decls) <= 16, "expected 1 to 16 Gemini functions")
    fns = [(fn, vertex_schema(fn["parameters"])) for fn in decls]
    choice = request["toolConfig"]["functionCallingConfig"]
    names = [fn["name"] for fn, _ in fns]
    allowed_names = choice.get("allowedFunctionNames", names)
    check(choice["mode"] == "ANY" and isinstance(allowed_names, list) and set(allowed_names) <= set(names)
          and len(allowed_names) >= 1, "expected forced Gemini function")
    return system, turns, [pair for pair in fns if pair[0]["name"] in allowed_names]


def read_request_turns(provider, request):
    if provider == "anthropic":
        return request_turns(request)
    try:
        reader = {"openai": chat, "azure": chat, "bedrock": bedrock, "vertex": vertex}[provider]
        system, turns, fns = reader(request)
        check(system == "" or is_text(system), "expected plain instructions")
        tools = []
        for fn, schema in fns:
            entry = {"name": fn["name"], "input_schema": schema}
            if "description" in fn:
                entry["description"] = fn["description"]
            tools.append(entry)
        validate_tools(tools)
        contract = {"system": system, "tool": tools[0]} if len(tools) == 1 else {"system": system, "tools": tools}
        return contract, _format_turns_text(turns), turns
    except (TypeError, KeyError, AttributeError, RecursionError) as exc:
        raise ValueError("unsupported saved request shape") from exc


def read_request(provider, request):
    contract, text, _turns = read_request_turns(provider, request)
    return contract, text


def read_response(provider, request, response, name_or_names):
    try:
        if provider == "anthropic":
            fields = source_fields(response, name_or_names)
            check(response.get("model") == request["model"], "Claude model ID mismatch")
            return request["model"], fields
        multi = not isinstance(name_or_names, str)
        allowed = set(name_or_names) if multi else {name_or_names}
        if provider in ("openai", "azure"):
            choice = one(response["choices"])
            msg = choice["message"]
            check(choice["finish_reason"] == "tool_calls" and msg["role"] == "assistant"
                  and not msg.get("refusal"), "incomplete chat function call")
            call = one(msg["tool_calls"])
            fn = call["function"]
            check(call["type"] == "function" and fn["name"] in allowed and isinstance(fn["arguments"], str),
                  "unexpected function call")
            fields = parse(fn["arguments"])
            model = identifier(response["model"])
            selected = fn["name"]
        elif provider == "bedrock":
            msg = response["output"]["message"]
            check(response["stopReason"] == "tool_use" and msg["role"] == "assistant",
                  "incomplete Converse response")
            fn = one(msg["content"])["toolUse"]
            fields, model, selected = fn["input"], identifier(request["modelId"]), fn["name"]
        elif provider == "vertex":
            candidate = one(response["candidates"])
            msg = candidate["content"]
            check(candidate["finishReason"] == "STOP" and msg["role"] == "model",
                  "incomplete Gemini response")
            fn = one(msg["parts"])["functionCall"]
            fields, model, selected = fn["args"], identifier(response["modelVersion"]), fn["name"]
        else:
            raise ValueError("unknown source format")
        check(selected in allowed and isinstance(fields, dict), "expected matching function arguments")
        if multi:
            return model, {"tool": selected, "arguments": fields}
        return model, fields
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError("unsupported saved response shape") from exc
