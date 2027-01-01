# Move a workflow to local hardware

## Starter workflows

- **Incident (default):** `carryform-diff init private/incident --workflow incident` extracts affected component, customer scope, production recovery, and supporting sentence citations.
- **Planning:** `carryform-diff init private/planning --workflow planning` chooses the next CSV export step and identifies missing prerequisites.
- **Coding:** `carryform-diff init private/coding --workflow coding` reviews a Python limit check and selects a boundary test without executing code.
- **Strategy:** `carryform-diff init private/strategy --workflow strategy` decides whether to pause, pilot, or expand based on repeat-use evidence.

Each starter writes fictional data with a 30-day authority declaration. For your own data, start with `carryform-diff import` or `carryform-diff init --blank`.

## 1. Record permitted uses

Run `carryform-diff init private/mine --blank` and edit `private/mine/authority.json` before importing inputs, or let `carryform-diff import --owner <owner> --retain-days <N>` create it explicitly.

```json
{"owner":"YOUR_AUTHORIZED_OWNER","uses":["map","fit","run","replay"],"retain_until":"YYYY-MM-DD"}
```

Pass `--allow-embed` to `import` or `proxy` only if you are authorized to store approved few-shot examples inside `local.json`. Expired or altered authority blocks every downstream command.

## 2. Import and review saved API calls

```sh
carryform-diff import saved-logs.jsonl private/mine --owner ops-team --retain-days 30 --allow-embed
carryform-diff review private/mine
```

`import` accepts Anthropic Messages, OpenAI/Azure Chat Completions, Bedrock Converse, Vertex AI Gemini, LiteLLM/Helicone/Langfuse exports, or directories containing `*request*.json` and `*response*.json` pairs. API keys and bearer tokens are scrubbed before writing.

`review` steps through each unreviewed call so you can approve (`a`), edit the JSON (`e`), save an approved few-shot demonstration (`x`), or skip (`s`). Keep demonstration inputs separate from replay cases. `--save-examples` also copies approvals and edits into the example file. Split those copies out before fitting, since replay rejects overlapping inputs. Omit `--allow-embed` and `--examples` if you do not have permission or demonstrations.

## 3. Plan, fetch, and fit

Check memory across the target catalog with quantized KV cache (`q8` halves KV cache memory compared to `f16`):

```sh
carryform-diff plan --context 1024 --kv-type q8 --device auto
carryform-diff fetch granite33-2b-q4 private/granite.gguf
carryform-diff fit private/mine granite33-2b-q4 private/granite.gguf --context 1024 --examples --kv-type q8
```

Key `fit` flags:
- The pinned GGUF release selects CPU for `--device auto` even when a GPU is present. Explicit offload requires a compatible release. MLX and vLLM use the selected manifest's device.
- Accelerator peak memory is the maximum sampled resident memory of the process tree at completed operations. Shared pages can count more than once. Short spikes and device VRAM are outside this measurement.
- `--kv-type q8|f16|q4` (quantized KV cache + Flash Attention; default `q8`).
- `--max-output-tokens N` (default `128`, recorded in `local.json`).
- `--example-format auto|system|chat` (`auto` uses chat-turn few-shot examples for Granite/Llama/ChatML/Gemma/Mistral and inline system examples for OLMo 2).
- `--backend openai-compat --endpoint http://127.0.0.1:11434 --model-name <name>` to test an already-running local server strictly on loopback (emits an unpinned-weights warning). Without a server tokenizer, fit and inference conservatively budget UTF-8 bytes plus chat framing. The actual server template and token count may differ.

## 4. Replay, inspect HTML reports, and compare trials

```sh
carryform-diff replay private/mine --save --html private/readiness.html --md private/readiness.md
carryform-diff run private/mine new-input.txt
```

- Pass `--include-values` only if authorized to include input/answer excerpts in the HTML/Markdown report; raw text is redacted by default.
- Pass `--monthly-calls`, `--api-cost-per-1k`, and `--local-monthly-cost` to pre-populate the offline cost worksheet in the HTML report.
- Print the HTML report directly from your browser (`Cmd+P` / `Ctrl+P`) for a clean executive PDF.

To screen multiple matched candidates against hard quality, latency, and peak-RAM limits:

```sh
carryform-diff optimize \
  --trial private/trial-a 100 \
  --trial private/trial-b 150 \
  --max-failure 0 --max-regression 0 --max-ms 10000 --max-peak-mib 4096 \
  --html private/trials.html
```

## 5. Hand off to Carryform Platform

- **Local Work handoff (metadata receipt):** `carryform-diff handoff private/mine` writes `handoff.json` (`carryform.handoff/1`) for local execution inside Carryform Work.
- **Adapter training bundle (without weights):** `carryform-diff export-bundle private/mine -o private/mine-bundle.tar.gz` creates a verified `carryform.diff-bundle/1` archive with SHA-256 `manifest.json` (and optional Ed25519 signature via `--sign-key` or `--generate-key`, which proves origin only, not permission).

## 6. Compare existing JSONL files (zero-dependency core)

```sh
python carryform_diff.py approved.jsonl before.jsonl after.jsonl --strict --html diff.html
```

Each line holds `{"id": "...", "fields": {...}}`. A field counts once as `kept`, `lost`, `fixed`, or `missed`. Missing keys differ from explicit `null`, and booleans differ from integers (`true` != `1`). Run `carryform-diff bench` to measure comparator throughput locally.

## Exit codes

- `0`: command succeeded (and all recorded cases matched approvals on `replay`, or a feasible trial qualified on `optimize`).
- `1`: `replay` has local errors (`HOLD - local errors remain`), `optimize` has no feasible trial (`HOLD - no feasible trial`), or file comparator detected regressions.
- `2`: malformed input, missing/expired authority, hash mismatch, or insufficient RAM.
- `3`: local generation or output schema validation failed.
