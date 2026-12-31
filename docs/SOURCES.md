# Map a saved API call

Use a local copy of completed, non-streaming function calls. These adapters read saved request and response **bodies**. They never log in to your provider or fetch an account export. No provider SDK is needed.

You can either prepare `request.json` and `cases.jsonl` directly or run `carryform-diff import` on an existing JSONL export from Anthropic, OpenAI, LiteLLM, Helicone, or Langfuse.

## Quick import workflow

```sh
carryform-diff import saved-claude-logs.jsonl private/mine --owner your-team --retain-days 30
carryform-diff review private/mine
carryform-diff map private/mine --cases
```

`import` auto-detects the provider, strips API keys and bearer tokens, writes `authority.json` and `request.json`, and queues unreviewed calls in `pending.jsonl`. `review` steps through each case in your terminal so you can approve, edit, or save few-shot demonstrations into `examples.jsonl`.

## Manual mapping workflow

1. Run `carryform-diff init private/mine --blank`. Record `map`, `fit`, `run`, and `replay` permissions and a retention date in [authority.json](WORKFLOW.md#1-record-the-permitted-uses) before placing records in this directory.
2. Save one representative API request body as `request.json`. It defines the system instruction and 1 to 16 tools.
3. Put each pair in `cases.jsonl` with a unique opaque `id`, optional `group`, `request`, `response`, and human-`approved` arguments.
4. Run `map` to inspect the mapping, then `fit` to pin a local model and schema. Pass the same `--provider` to both commands.

```sh
carryform-diff map private/mine --provider openai --cases
carryform-diff fit private/mine olmo2-1b-q4 private/olmo.gguf --provider openai --context 1024
carryform-diff replay private/mine --save --html private/readiness.html
carryform-diff run private/mine new-input.txt
```

## Supported provider adapters

| `--provider` | Supported request features | Response used for comparison |
| --- | --- | --- |
| `anthropic` (default) · [Messages](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | 1 to 24 plain text turns ending in a user turn, optional system text/blocks, 1 to 16 forced tools (`tool` or `any`). | One `tool_use` block with `input`, stop reason `tool_use`, matching model ID. |
| `openai` · [Chat Completions](https://platform.openai.com/docs/guides/function-calling?api-mode=chat) | Optional system or developer message, 1 to 24 user/assistant text turns, 1 to 16 functions, `tool_choice` of `required` or named function. | Single assistant choice finishing with `tool_calls` and one JSON arguments string. |
| `azure` · [Azure OpenAI](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/function-calling) | Same Chat Completions subset. Include the deployment name as `model`. | Same response shape. The response model ID identifies the source. |
| `bedrock` · [Amazon Converse](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html) | Include `modelId`, 1 to 24 text turns, optional `system` blocks, `toolConfig` with 1 to 16 `toolSpec.inputSchema.json` entries and forced `toolChoice`. | `stopReason` of `tool_use`, one `output.message.content` block with `toolUse.input`. |
| `vertex` · [Gemini generateContent](https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/function-calling) | 1 to 24 user/model text turns, optional `systemInstruction`, 1 to 16 `functionDeclarations`, `functionCallingConfig.mode` of `ANY`. | One `STOP` candidate with one `functionCall.args` object and `modelVersion`. |

## Supported JSON Schema & multi-tool contracts

- **Field types:** `string` enums (up to 64 choices), constrained `string` (`maxLength`, `minLength`, `pattern`, `format: "date"` / `"date-time"`), `boolean`, `integer` and `number` (with `minimum`/`maximum`), optional/nullable fields (`type: ["string", "null"]` or `nullable: true`), `evidence` line-number arrays, and bounded arrays of strings or enums (`maxItems` <= 32).
- **Multi-tool routing (2 to 16 tools):** When a request declares multiple tools, Carryform validates and diffs both the selected tool name (`tool`) and its arguments (`arguments`), compiling a `oneOf` grammar so local generation can only pick a declared tool with valid arguments.
- **Multi-turn conversations:** Up to 24 alternating `user`/`assistant` plain-text turns ending in a `user` turn are formatted into each local target's native chat template.

Sampling and provider execution settings never transfer automatically. Omit credentials and request headers. Leave out records that depend on images, live web search, hidden reasoning, or missing application state.

## Worked Chat Completions example

```jsonl
{"id":"a1","group":"export","request":{"model":"example-1","messages":[{"role":"user","content":"The format is approved."}],"tools":[{"type":"function","function":{"name":"check_format","parameters":{"type":"object","properties":{"approved":{"type":"boolean"}},"required":["approved"],"additionalProperties":false}}}],"tool_choice":"required"},"response":{"model":"example-1","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"check_format","arguments":"{\"approved\":true}"}}]}}]},"approved":{"approved":true}}
```

For additional multi-turn, multi-tool, and provider fixtures see [test_migration.py](test_migration.py) and [test_extended.py](test_extended.py).
