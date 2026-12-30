# Move a workflow to a local CPU

## Planning

Use `init private/planning --workflow planning` to inspect a CSV export plan. The workflow asks which task is next and which prerequisite is missing. Verify both answers together.

## Coding

Use `init private/coding --workflow coding` for a Python limit review. The model chooses an operator change and a boundary test. It cannot edit files or run code.

## Strategy

Use `init private/strategy --workflow strategy` to distinguish customer interest from repeat use. Review the rollout decision and its reason separately.

Each starter generates fictional data with a 30-day declaration. For your own material start with a blank directory and write your own declaration. If you use notes or code without a hosted baseline, define the tool with the schema below, use a representative prompt to fit, then run fresh text. Skip replay until you have matched records. See [other provider formats](SOURCES.md).

## Claude walkthrough

Use this path for one structured action your application already asks Claude to propose. Keep your application responsible for permissions, confirmation and side effects. A correct JSON shape can still contain a consequential mistake.

## 1. Record the permitted uses

Run `carryform-diff init private/mine --blank`. Edit `private/mine/authority.json` **before** processing any records. Replace both placeholders, including the last permitted day in UTC, and remove any operations you are not authorized to perform. The template will fail until you supply a valid date.

```json
{"owner":"YOUR_AUTHORIZED_OWNER","uses":["map","fit","run","replay"],"retain_until":"YYYY-MM-DD"}
```

Use only material you have permission to process for the listed uses. `fit` stores the system text and tool definition, `run` processes new text and `replay` reads saved inputs, responses and approvals. Add `embed` only if you are allowed to copy approved examples into the recipe and use them in future prompts. Never put credentials, headers, hidden thinking, unrelated logs or other users' conversations in these files.

Diff trusts the local operator, clock, packages and filesystem. This record is a declaration. The CLI cannot authenticate consent or delete retained data for you. Expired use or a changed record blocks the recipe. Restrict access and remove all copies and derived files at expiry or revocation. Store on a local disk outside synced folders.

## 2. Save a request

Put a single [Messages request](https://platform.claude.com/docs/en/api/messages/create) body in `request.json`. This fictional sample illustrates a different tool from the incident demo.

```json
{
  "model": "claude-synthetic",
  "max_tokens": 128,
  "system": "Report whether the customer explicitly confirmed the fix.",
  "tools": [{
    "name": "record_fix",
    "input_schema": {
      "type": "object",
      "properties": {"confirmed": {"type": "boolean"}},
      "required": ["confirmed"],
      "additionalProperties": false
    }
  }],
  "tool_choice": {"type": "tool", "name": "record_fix"},
  "messages": [{"role": "user", "content": "The customer confirmed the fix."}]
}
```

- Use one plain system string, one user message (string or single text block), and one forced tool (`tool` or `any`). A tool description is optional. No images, conversation history, server tools or parallel actions.
- Use 1–12 required top-level fields. Use booleans or strings with a closed `enum` of up to 64 choices. The special field `evidence` can be an array with `items` equal to `{"type":"integer"}`. Its values reference distinct, nonblank physical lines, numbered from 1. Use one sentence per line for sentence evidence.
- The CPU recipe uses the tool and system text. It checks the sample user message fits, then discards that message. The local decoder defaults to greedy generation and reserves 128 output tokens. Use `--temperature` at fit time to opt into sampling. Source sampling settings are never inherited. Oversized inputs stop the run.
- For a field such as `recovery` with an `unknown` choice, `--cite recovery` constrains generation to one valid line for known values and `[]` for unknown. This checks the reference exists. A reviewer still needs to check what the line means.

## 3. Fit and run

After the [CPU setup](README.md#quickstart), use the exact model path you prepared.

```sh
carryform-diff fit private/mine olmo2-1b-q4 private/olmo.gguf --context 1024
carryform-diff run private/mine new-report.txt
```

Supply your own UTF-8 `new-report.txt`. The input is data. The CLI emits only a proposed tool name and arguments by default. Use `--json` for the surrounding measurements. Never dispatch an unreviewed proposal directly to an external system.

For few-shot prompting, put up to eight **independently approved** demonstrations in `examples.jsonl` and use `fit ... --examples` in a fresh directory with `embed` permission. Each line looks like this.

```jsonl
{"text":"Support is waiting for a response.","approved":{"confirmed":false}}
```

`local.json` includes the demonstrations in clear text. Keep it private. Fit never reads `cases.jsonl`. Keep whole incidents and their paraphrases separate from demonstrations. Replay rejects identical example texts after trimming whitespace. Human review must catch related cases and information embedded elsewhere in the prompt.

For a source-free run, keep only `local.json` and `authority.json` in the workflow directory. Keep the installed runtime and the GGUF at its recorded relative path. Run with new text. One call uses one pinned file. No model search or retry. Changing a recipe or model requires an explicit new fit. The digest detects accidental edits and cannot establish authorship.

## 4. Compare the decisions

Save one JSON object per line in `cases.jsonl`. Each must contain a unique opaque `id`, the original `request`, the corresponding complete [tool response](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls) and a separate `approved` object with the reviewer's correct arguments.

```jsonl
{"id":"trial1","request":{"model":"claude-synthetic","max_tokens":128,"system":"Report whether the customer explicitly confirmed the fix.","tools":[{"name":"record_fix","input_schema":{"type":"object","properties":{"confirmed":{"type":"boolean"}},"required":["confirmed"],"additionalProperties":false}}],"tool_choice":{"type":"tool","name":"record_fix"},"messages":[{"role":"user","content":"The customer confirmed the fix."}]},"response":{"model":"claude-synthetic","role":"assistant","stop_reason":"tool_use","content":[{"type":"tool_use","id":"toolu_x","name":"record_fix","input":{"confirmed":false}}]},"approved":{"confirmed":true}}
```

Use one exact Claude model ID that matches across paired requests and responses. Unresolved aliases, mismatched tools, incomplete responses and multiple calls are unsupported. Preserve the same system text, tool definition and input for each comparison. Missing source fields score as errors. A complete local response must satisfy its schema.

```sh
carryform-diff replay private/mine --json
```

Replay never puts the saved response or the approval from that row in the prompt. It reports disagreements without printing raw answers. Keep IDs and field names free of customer information. A schema failure or interrupted run stops the comparison. A clean replay covers only the cases you supplied. Use an untouched sample and a separate release decision before switching production traffic.

## How the laptop estimate works

Run `carryform-diff plan --context 1024` to compare all targets in one pass, or `carryform-diff plan olmo2-1b-q4 --context 1024` to check just one. The command reads host information without fetching or loading weights. It exits 2 when none of the requested targets fit. Choose the target explicitly at fetch and fit time.

`plan` starts with available RAM, reserves 1,024 MiB, then applies any lower `--budget-mib` cap. It adds the GGUF size, 640 MiB of estimated runtime overhead and an FP16 key/value cache. [The model configuration](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/blob/main/config.json) gives 16 layers, 16 KV heads and 128 values per head, or 128 KiB per token for keys and values together. The largest estimated fit among 4096, 2048, 1024 and 512 tokens wins unless you specify `--context`. Threads default to at most four physical cores. Set `--threads` to override.

This estimate cannot enforce a hard memory ceiling or guarantee CPU compatibility. `run --json` and `replay --json` measure the process peak working set on Windows or peak resident memory on Linux/macOS. Load and generation timings exclude weight verification. They are observations on one machine. For a load failure check available RAM, the wheel's CPU instruction requirements and the pinned runtime version. No GPU is required.

For [7B Q4](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct-GGUF/blob/caedbd2dcb1a9aa5ee9450a091c5db5632aebccb/olmo-2-1124-7B-instruct-Q4_K_M.gguf) the [configuration](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct/blob/main/config.json) has 32 layers and 32 KV heads. That candidate uses 512 KiB per token and an unverified 1,536 MiB allowance instead of the 1B estimates above. Check actual peaks before any deployment.

## Compare trials

To reproduce the [two-trial example](README.md#compare-candidates), first complete the quickstart. Keep the same weights, context and cases. Leave out the examples on the second fit.

```sh
carryform-diff init private/base --workflow coding
carryform-diff fit private/base olmo2-1b-q4 private/olmo.gguf --context 1024
carryform-diff replay private/base --save
carryform-diff optimize --trial private/base 100 --trial private/coding 150 --max-failure 0 --max-regression 0 --max-ms 10000 --max-peak-mib 2048
```

The default is greedy. For a sampled candidate set `--temperature` at fit time, between 0 and 2. Replay derives one stable local seed per case ID. Supply one row per saved observation with the same `group` for related requests. A missing group defaults to that row's ID. Identical inputs need distinct IDs and a shared group. Do not multiply one source answer to imply repeated source measurements. A sampled `run --json` reports its new seed.

For each group, compute the fraction of rows that miss at least one approved field. Average the fractions across groups for `failure_mean`. Do the same for a previously correct field that becomes wrong to get `regression_mean`. A gain never cancels a regression. The limits apply to the **fraction of groups with any such event**, a stricter measure. These are descriptive estimates from the supplied workload. They cannot establish population probabilities or control selection bias.

Only completed trials can be compared. A device error or malformed result stops replay without creating a complete trial. Do not drop bad rows or treat failed trials as successes. The saved report includes opaque IDs, field names, timings, counts and fingerprints. Keep the recipe, authority, cases and report together. Changed case order, source, contract or approvals block comparison. Integrity checks assume trusted local files.

Use the fully allocated cost of each matched trial in US cents, including hardware, idle time, energy, operation, review, rights and rebuild work. Divide by the number of fully correct, on-time rows. Zero accepted results, excess observed latency or peak process memory, or a risk above either limit excludes the trial. Latency covers tokenization through validation with weights loaded, excluding startup, file verification and queueing. Ties favor lower latency, then lower memory. This is development selection. Validate on untouched groups and measure actual avoidable provider charges before claiming savings.

Exit 0 means success for the selected command. Exit 1 means a replay has local errors or no trial meets the limits. Exit 2 covers malformed inputs, authorization and setup. Exit 3 means local generation or output validation failed. The original file comparison instead exits 1 on new losses, plus existing misses with `--strict`.

## Compare existing files

To compare predictions you already have, save three local UTF-8 files. Give each file one JSON object per line and the same set of case IDs. A row looks like this.

```jsonl
{"id":"case-01","fields":{"confirmed":true,"team":"support"}}
```

Use human decisions for the first file, the saved source predictions for the second and local predictions for the third. From the checkout, run the comparator without installing the CPU extra.

```sh
python carryform_diff.py private/approved.jsonl private/before.jsonl private/after.jsonl
```

Add `--strict` to fail on every local error or `--json` for a full machine-readable report. This command compares recorded answers only. The separate `replay` command generates new local answers from the fitted workflow.

The three-file comparator ignores row order and object key order. Each approved top-level field counts once. Array order, case and JSON types matter. Use strings for high-precision identifiers. An absent value misses even if the approved value is null. Duplicate keys, mismatched IDs and extra fields stop comparison. Use short ASCII IDs and field names starting with a letter or digit, followed by letters, digits, dots, underscores or hyphens, up to 96 characters total.

| Original | Replacement | Result |
| --- | --- | --- |
| Right | Right | Kept |
| Right | Wrong | Lost |
| Wrong | Right | Fixed |
| Wrong | Wrong | Missed |

Use `--json` to see every change. Terminal output shows the first 30. The [comparison code](carryform_diff.py) is usable on its own. The local commands require the other modules. Offline contract checks use a fake engine and exercise no pretrained weights.
