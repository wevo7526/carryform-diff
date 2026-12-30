# Map a saved API call

Use a local copy of a single completed, non-streaming function call. These adapters read request and response **bodies**. They never log in to your provider or fetch an account export. No SDK is needed. They have been exercised on fictional records. Real provider compatibility depends on the API version and shape you saved.

1. Run `carryform-diff init private/mine --blank`. Record `map`, `fit`, `run` and `replay` permissions and a retention date in [authority.json](WORKFLOW.md#1-record-the-permitted-uses) before placing records in this directory.
2. Save one representative API request body as `request.json`. It defines the system instruction and tool. Each case needs its own original request, response and separately approved fields.
3. Put each pair in `cases.jsonl` as shown below. Keep the provider, resolved model, system text and tool fixed. Give related variants and repeats a shared `group`. Use a new opaque `id` for every observation.
4. Run `map` to inspect the mapping. Then use `fit` to store the model and tool recipe. Pass the same `--provider` to both commands. Replay uses the saved format. Input for `run` is plain UTF-8 text.

```sh
carryform-diff map private/mine --provider openai --cases
carryform-diff fit private/mine olmo2-1b-q4 private/olmo.gguf --provider openai --context 1024
carryform-diff replay private/mine --save
carryform-diff run private/mine new-input.txt
```

## Supported subsets

| `--provider` | Required request | Response used for comparison |
| --- | --- | --- |
| `anthropic` (default) · [Messages](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) | One forced tool with `input_schema`. [Worked example](WORKFLOW.md#2-save-a-request). | One matching `tool_use` block with `input`, stop reason `tool_use`. Use the same model ID on both sides. |
| `openai` · [Chat Completions](https://platform.openai.com/docs/guides/function-calling?api-mode=chat) | Optional system or developer string, one user string, one function. Set `tool_choice` to `required` or name the function. | A single assistant choice finishing with `tool_calls` and one JSON arguments string. |
| `azure` · [Azure OpenAI](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/function-calling) | Same Chat Completions subset. Include the deployment name as `model`. | Same response shape. The response model ID identifies the source. |
| `bedrock` · [Amazon Converse](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html) | Include `modelId`. Use single text blocks and `toolConfig` with one `toolSpec.inputSchema.json` and forced `toolChoice`. | `stopReason` of `tool_use`, one `output.message.content` block with `toolUse.input`. |
| `vertex` · [Gemini generateContent](https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/function-calling) | One user text part, optional `systemInstruction`, one `functionDeclarations` entry, `functionCallingConfig.mode` of `ANY`. | One `STOP` candidate with one `functionCall.args` object. Include `modelVersion`. |

All adapters accept the same [small output schema](WORKFLOW.md#2-save-a-request). Sampling and provider execution settings do not transfer. Omit credentials and request headers. Leave out any records that depend on other turns, tools, attachments, live search, hidden reasoning or missing context. Check the exact source revision and terms yourself. A matching identifier cannot prove them.

## Worked Chat Completions example

Use the nested `request` object below as `request.json`. The complete line goes in `cases.jsonl`. Both model IDs are fictional.

```jsonl
{"id":"a1","group":"export","request":{"model":"example-1","messages":[{"role":"user","content":"The format is approved."}],"tools":[{"type":"function","function":{"name":"check_format","parameters":{"type":"object","properties":{"approved":{"type":"boolean"}},"required":["approved"],"additionalProperties":false}}}],"tool_choice":"required"},"response":{"model":"example-1","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"type":"function","function":{"name":"check_format","arguments":"{\"approved\":true}"}}]}}]},"approved":{"approved":true}}
```

For other shapes see the minimal [adapter fixtures](test_migration.py). The CLI rejects unsupported calls rather than asking a hosted model to fill in missing information.
