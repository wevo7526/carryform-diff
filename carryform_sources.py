"""Offline adapters for saved, single-turn, forced function calls."""
import re

from carryform_tool import check, is_text, parse, request_parts, source_fields, validate_tool


PROVIDERS = ("anthropic", "openai", "azure", "bedrock", "vertex")


def one(items):
    check(isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict),
          "expected exactly one object")
    return items[0]


def text_block(items):
    block = one(items)
    check(block.keys() == {"text"} and is_text(block["text"]), "expected plain text")
    return block["text"]


def identifier(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", value),
          "expected a model identifier, omit resource paths and account IDs")
    return value


def chat(request):
    check(request.keys() <= {"model", "messages", "tools", "tool_choice", "temperature",
                            "max_tokens", "max_completion_tokens", "parallel_tool_calls"},
          "unsupported Chat Completions request")
    identifier(request["model"])
    messages = request["messages"]
    check(isinstance(messages, list) and len(messages) in (1, 2)
          and all(isinstance(m, dict) and m.keys() == {"role", "content"} for m in messages)
          and messages[-1]["role"] == "user", "expected a single user turn")
    system = ""
    if len(messages) == 2:
        check(messages[0]["role"] in ("system", "developer"), "unexpected message role")
        system = messages[0]["content"]
    call = one(request["tools"])
    check(call.keys() == {"type", "function"} and call["type"] == "function", "expected function")
    fn = call["function"]
    check(fn.keys() <= {"name", "parameters", "description", "strict"}, "unsupported function")
    check(request["tool_choice"] in ("required", {"type": "function", "function": {"name": fn["name"]}}),
          "expected one required function")
    return system, messages[-1]["content"], fn, fn["parameters"]


def bedrock(request):
    check(request.keys() <= {"modelId", "messages", "system", "toolConfig", "inferenceConfig"},
          "unsupported Converse request")
    identifier(request["modelId"])
    user = one(request["messages"])
    check(user["role"] == "user", "expected user message")
    system = text_block(request["system"]) if "system" in request else ""
    config = request["toolConfig"]
    fn = one(config["tools"])["toolSpec"]
    check(config["toolChoice"] in ({"tool": {"name": fn["name"]}}, {"any": {}}),
          "expected a forced Converse tool")
    return system, text_block(user["content"]), fn, fn["inputSchema"]["json"]


def vertex_schema(schema):
    result = dict(schema)
    result["type"] = schema["type"].lower()
    if "properties" in schema:
        result["properties"] = {k: vertex_schema(v) for k, v in schema["properties"].items()}
    if "items" in schema:
        result["items"] = vertex_schema(schema["items"])
    return result


def vertex(request):
    check(request.keys() <= {"systemInstruction", "contents", "tools", "toolConfig", "generationConfig"},
          "unsupported generateContent request")
    user = one(request["contents"])
    check(user.get("role", "user") == "user", "expected user message")
    system = text_block(request["systemInstruction"]["parts"]) if "systemInstruction" in request else ""
    fn = one(one(request["tools"])["functionDeclarations"])
    choice = request["toolConfig"]["functionCallingConfig"]
    check(choice["mode"] == "ANY" and choice.get("allowedFunctionNames", [fn["name"]]) == [fn["name"]],
          "expected one forced Gemini function")
    return system, text_block(user["parts"]), fn, vertex_schema(fn["parameters"])


def read_request(provider, request):
    if provider == "anthropic":
        return request_parts(request)
    try:
        reader = {"openai": chat, "azure": chat, "bedrock": bedrock, "vertex": vertex}[provider]
        system, text, fn, schema = reader(request)
        check((system == "" or is_text(system)) and is_text(text), "expected plain instructions and text")
        tool = {"name": fn["name"], "input_schema": schema}
        if "description" in fn:
            tool["description"] = fn["description"]
        validate_tool(tool)
        return {"system": system, "tool": tool}, text
    except (TypeError, KeyError, AttributeError, RecursionError) as exc:
        raise ValueError("unsupported saved request shape") from exc


def read_response(provider, request, response, name):
    try:
        if provider == "anthropic":
            fields = source_fields(response, name)
            check(response.get("model") == request["model"], "Claude model ID mismatch")
            return request["model"], fields
        if provider in ("openai", "azure"):
            choice = one(response["choices"])
            msg = choice["message"]
            check(choice["finish_reason"] == "tool_calls" and msg["role"] == "assistant"
                  and not msg.get("refusal"), "incomplete chat function call")
            call = one(msg["tool_calls"])
            fn = call["function"]
            check(call["type"] == "function" and fn["name"] == name and isinstance(fn["arguments"], str),
                  "unexpected function call")
            fields = parse(fn["arguments"])
            model = identifier(response["model"])
        elif provider == "bedrock":
            msg = response["output"]["message"]
            check(response["stopReason"] == "tool_use" and msg["role"] == "assistant",
                  "incomplete Converse response")
            fn = one(msg["content"])["toolUse"]
            fields, model = fn["input"], identifier(request["modelId"])
        elif provider == "vertex":
            candidate = one(response["candidates"])
            msg = candidate["content"]
            check(candidate["finishReason"] == "STOP" and msg["role"] == "model",
                  "incomplete Gemini response")
            fn = one(msg["parts"])["functionCall"]
            fields, model = fn["args"], identifier(response["modelVersion"])
        else:
            raise ValueError("unknown source format")
        check(fn["name"] == name and isinstance(fields, dict), "expected matching function arguments")
        return model, fields
    except (TypeError, AttributeError, KeyError) as exc:
        raise ValueError("unsupported saved response shape") from exc
