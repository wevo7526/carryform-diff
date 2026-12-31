<h1 align="center"><img src="assets/banner.svg" width="100%" alt="Carryform Local: Migrate off Claude. Own your intelligence."></h1>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-084732?style=flat-square">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-084732?style=flat-square">
  <img alt="Zero-dependency core" src="https://img.shields.io/badge/core-zero%20dependencies-146548?style=flat-square">
  <img alt="Works 100% offline" src="https://img.shields.io/badge/runtime-100%25%20offline-082F24?style=flat-square">
</p>

<p align="center">
  <a href="#10-second-quickstart"><strong>Quickstart</strong></a> &nbsp;Â·&nbsp;
  <a href="#bring-your-saved-api-calls">Saved API formats</a> &nbsp;Â·&nbsp;
  <a href="#real-world-claude-migration-3-steps">Real traffic workflow</a> &nbsp;Â·&nbsp;
  <a href="#install-by-platform">Install</a> &nbsp;Â·&nbsp;
  <a href="#hold-to-pass-a-real-local-run">Verified run</a> &nbsp;Â·&nbsp;
  <a href="#carryform-local-vs-carryform-platform">CLI vs. Platform</a>
</p>

## Migrate off Claude. Own your intelligence.

**Test whether a local open-weights model can replace a hosted API decision without losing the expert corrections you already taught your system.**

Carryform Local compiles saved tool calls into a pinned, offline local recipe, replays your held-out cases with grammar-constrained decoding, and counts every **kept**, **lost**, **fixed**, and **missed** field against human approvals. A gain never cancels a loss. Once verified, you can remove the hosted records and run completely offline on hardware you own.

<img src="assets/pipeline.svg" width="100%" alt="Saved API call -> local model -> decision diff">

---

## 10-second quickstart

Carryform Local is free under the MIT license. The package and command remain `carryform-diff`. Run the built-in comparison with Python 3.10+ and the standard library:

```sh
# From this checkout (zero external dependencies)
python carryform_diff.py --demo

# Or via uvx / pip
uvx --from git+https://github.com/wevo7526/carryform-diff.git carryform-diff --demo
```

Compare three existing JSONL files (approved answers, hosted baseline, local candidate) and emit an offline HTML readiness report:

```sh
carryform-diff approved.jsonl before.jsonl after.jsonl --html readiness.html --md readiness.md
```

Exit code **1** blocks CI whenever `lost > 0` (or when any error remains with `--strict`). On a single laptop CPU, the zero-dependency comparator checks **80,000 fields in ~88 ms (~900,000 fields/sec, 0.11 MiB heap)**.

---

## Work in the terminal

Start with `carryform-diff tui` or run `python carryform_diff.py tui` from this checkout. Use `/help` for commands and `/hardware` for a local device check. The shell keeps a fitted GGUF warm across tasks and streams provisional fields before validation. Use a reviewed recipe and the local extra for inference. Only enter text you are permitted to process.

```text
carryform-diff tui private/triage
/hardware
/set threads 2
/load
Customer reports that production remains unavailable after the staging fix.
/save proposal.json
/unload
/quit
```

Direct mode checks the recipe, authority and expiry on each run. `/set device cpu`, `/set kv_type q8`, `/set gpu_layers 12` and `/set budget 4096` change execution settings for this session only. Choose an available accelerator explicitly before setting offload layers. A change releases the loaded engine. Use `/replay` to compare the original fitted settings against authorized held-out decisions. Session overrides are excluded. Check the actual deployment configuration separately. The terminal never executes a proposal.

**Optional shared workspace.** With Carryform Companion running, use `/connect` and paste a fresh one-time code at the hidden prompt. Each terminal and browser tab needs its own code. This mode needs only the standard library and the local Companion. It talks directly to IPv4 loopback on port 3479. Use `/workflow` to see installed tasks and saved workflows with their ordered model choices. Select one with `/workflow NAME`, attach an existing workspace file with `/files NAME` or a local text file with `/file PATH`, and enter the task. Use `/paste` for multiple lines. A saved workflow runs all listed steps. Check results with `/history` and `/show ID`. Use `/save` to apply a completed result to the shared workspace. Terminal output may remain in scrollback. Companion stores task history under its local retention policy. Changing hardware settings there affects all paired clients.

## Bring your saved API calls

Carryform Local includes **five offline provider adapters** (`carryform_sources.py`) that read saved single-turn or multi-turn request/response bodies without provider keys, logins, or SDKs:

| Provider (`--provider`) | Format supported | Multi-turn & Multi-tool |
| --- | --- | --- |
| `anthropic` (default) | Claude Messages API (`tools` + `tool_choice`) | Up to 24 turns, 1 to 16 tools |
| `openai` | OpenAI Chat Completions (`function` tools) | Up to 24 turns, 1 to 16 tools |
| `azure` | Azure OpenAI Chat Completions | Up to 24 turns, 1 to 16 tools |
| `bedrock` | Amazon Bedrock Converse (`toolConfig`) | Up to 24 turns, 1 to 16 tools |
| `vertex` | Google Vertex AI Gemini (`functionDeclarations`) | Up to 24 turns, 1 to 16 tools |

Supports closed enums, `boolean`, bounded `integer`/`number`, constrained `string` (`maxLength`, `pattern`, `format: date`), optional/nullable fields, bounded string/enum arrays, and `evidence` line-number citations. See [SOURCES.md](SOURCES.md) for shapes and fixtures.

---

## Real-world Claude migration (3 steps)

Have saved Anthropic, OpenAI, LiteLLM, Helicone, or Langfuse JSONL exports (or capture local calls through the loopback-only `127.0.0.1` shadow proxy)?

```sh
# 1. Import saved logs (auto-detects provider, strips API keys, records authority & expiry)
carryform-diff import claude-logs.jsonl private/triage --owner ops-team --retain-days 30

# 2. Step through cases in your terminal to approve or edit the saved calls
carryform-diff review private/triage

# 3. Fit a pinned local model, replay, and generate an offline HTML readiness report
carryform-diff plan --context 1024 --kv-type q8
carryform-diff fetch granite33-2b-q4 private/granite.gguf
carryform-diff fit private/triage granite33-2b-q4 private/granite.gguf --context 1024 --kv-type q8
carryform-diff replay private/triage --save --html private/readiness.html --md private/readiness.md
```

Already running Ollama, `llama-server`, vLLM, or LM Studio locally? Test any local model immediately without re-downloading GGUFs (loopback-only; Carryform warns that live servers cannot be SHA-256 weight-pinned):

```sh
carryform-diff fit private/triage granite33-2b-q4 --backend openai-compat --endpoint http://127.0.0.1:11434 --model-name granite3.3:2b
```

The shadow proxy checks capture permission before forwarding and again before writing. A rejected request returns 403 before forwarding. After the upstream service responds, its status and body are preserved. Check the `X-Carryform-Capture` response header for `saved`, `skipped` (unsupported body), `permission-denied` or `write-failed`. Do not repeat a completed provider request to recover a missing capture.

Need to capture local dev traffic cleanly? Run the localhost-only secret-scrubbing proxy (binds `127.0.0.1` only, never `0.0.0.0`):

```sh
carryform-diff proxy private/capture --upstream https://api.anthropic.com --port 8787 --owner ops-team
```

---

## HOLD to PASS: a real local run

Below is a real, executed end-to-end migration run on the built-in fictional incident extraction workflow (`--workflow incident`, 3 cases, 12 required fields with `--cite recovery` citation enforcement, 4 approved demonstrations) executed offline on one Windows x64 laptop (Intel Core Ultra 5 125U, CPU only, `llama-cpp-python 0.3.19`, Q8 KV cache + prefix KV cache reuse):

### Step 1: Small 1B baseline hits `HOLD`

```sh
carryform-diff init private/olmo-inc --workflow incident
carryform-diff fetch olmo2-1b-q4 private/olmo.gguf
carryform-diff fit private/olmo-inc olmo2-1b-q4 private/olmo.gguf --context 1024 --examples --cite recovery --kv-type q8
carryform-diff replay private/olmo-inc --save
```

Observed output (exit code `1`):

```diff
  claude-synthetic  11/12 fields
  olmo2-1b-q4       10/12 fields  2/3 exact cases
  3 groups  1 with errors  1 with new losses

- LOST    restored / evidence
- LOST    restored / recovery
+ FIXED   restored / scope

  Process peak 1450.8 MiB, load 718 ms, generation 7002 ms total (warm cases: 1460 ms, 1495 ms)
  HOLD - local errors remain
```

The 1B model fixed the baseline's scope error on `restored`, but lost `recovery` and `evidence`. Because gains never cancel losses, the gate holds.

### Step 2: Step up to verified `granite33-2b-q4` and clear the gate

```sh
carryform-diff init private/granite-inc --workflow incident
carryform-diff fetch granite33-2b-q4 private/granite.gguf
carryform-diff fit private/granite-inc granite33-2b-q4 private/granite.gguf --context 1024 --examples --cite recovery --kv-type q8
carryform-diff replay private/granite-inc --save --html private/granite-readiness.html
```

Observed output (exit code `0`):

```diff
  claude-synthetic  11/12 fields
  granite33-2b-q4   12/12 fields  3/3 exact cases
  3 groups  0 with errors  0 with new losses

+ FIXED   restored / scope

  Process peak 2724.0 MiB, load 1398 ms, generation 12903 ms total (warm cases: 2191 ms, 2334 ms)
  All recorded cases matched approvals. Review before use.
```

> **Honest scope note:** These numbers come from a real local execution on real verified GGUF weights, using the built-in fictional 3-case incident fixture. Clearing a 3-case development fixture does not qualify production traffic; always validate on an untouched holdout sample before retiring a hosted workflow.

Compare matched trials against your latency, memory, and risk ceilings:

```sh
carryform-diff optimize \
  --trial private/olmo-inc 100 \
  --trial private/granite-inc 150 \
  --max-failure 0 --max-regression 0 --max-ms 15000 --max-peak-mib 4096 \
  --html private/trials.html
```

---

## Install by platform

The JSONL decision comparator (`carryform_diff.py`) needs only Python 3.10+. To run local GGUF inference, install the `[local]` extra for your hardware:

### macOS (Apple Silicon / Metal)

```sh
uv venv --python 3.12 && source .venv/bin/activate
CMAKE_ARGS="-DGGML_METAL=on" uv pip install ".[local]"
carryform-diff plan --device metal --kv-type q8
```

### Linux (CPU or NVIDIA CUDA)

```sh
uv venv --python 3.12 && source .venv/bin/activate

# CPU
uv pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu ".[local]"

# NVIDIA CUDA 12.x
uv pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 ".[local]"
carryform-diff plan --device auto --kv-type q8
```

### Windows (CPU or NVIDIA CUDA)

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1

# CPU (0.3.19 is the tested AVX2 wheel; 0.3.29/0.3.38 CPU wheels can crash with illegal instructions on AVX2 CPUs)
uv pip install --index https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary llama-cpp-python "llama-cpp-python==0.3.19" ".[local]"

# NVIDIA CUDA 12.x
uv pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 ".[local]"
```

Optional Ed25519 bundle signing extra: `uv pip install ".[sign]"`.

---

## Verified local target catalog

| Target | Developer / Origin | License | Download | Hash status |
| --- | --- | --- | ---: | --- |
| `olmo2-1b-q4` (default) | Ai2 (US) | Apache-2.0 | 936 MB | SHA-256 verified, tested locally |
| `olmo2-1b-q8` | Ai2 (US) | Apache-2.0 | 1.58 GB | SHA-256 verified |
| `olmo2-7b-q4` | Ai2 (US) | Apache-2.0 | 4.47 GB | SHA-256 verified |
| `granite33-2b-q4` | IBM (US) | Apache-2.0 | 1.55 GB | SHA-256 verified, tested locally |
| `llama32-3b-q4`, `llama31-8b-q4`, `gemma3-4b-q4`, `mistral-7b-q4`, `qwen25-3b/7b/14b-q4` | Meta / Google / Mistral / Alibaba | Family license | Catalog template | Unverified hash (use `--backend openai-compat` or pin a verified SHA-256) |

`--kv-type q8` (default) uses quantized 8-bit KV cache + Flash Attention to cut KV memory by 50% compared to FP16, while prefix KV cache reuse keeps the evaluated system prompt and few-shot examples resident across cases. A failed run never silently switches models.

---

## Starter workflows

| Workflow | Flag | What it tests |
| --- | --- | --- |
| Incident extraction (default) | `--workflow incident` | Component, scope, production recovery, and supporting line citations |
| Planning | `--workflow planning` | Next export step and missing prerequisite |
| Coding | `--workflow coding` | Python comparison boundary fix and exact-limit test |
| Strategy | `--workflow strategy` | Pause, pilot, or expand rollout decision from usage evidence |

---

## Carryform Local vs. Carryform Platform

The free Local CLI works without a subscription. Planned options include **Solo** ($49.99 USD per month for the individual workstation) and **Enterprise** (custom pricing for organizations). The paid plans are separate from this MIT package.

When a base local model cannot clear the gate with prompting alone, export your verified workflow (without weights) via `carryform-diff export-bundle private/triage -o triage.tar.gz` and hand it off to Carryform Platform:

| Capability | Carryform Local (Free, MIT, Local CLI) | Carryform Platform (`carryform.co`) |
| --- | --- | --- |
| Zero-dependency field-level diff & CI gate | Included (`.github/workflows/gate-example.yml`) | Uses the same regression contract |
| Offline provider adapters (Claude, OpenAI, Azure, Bedrock, Vertex) | Included | Consumes exported `carryform.diff-bundle/1` archives |
| Single-node local replay, Q8 KV cache & HTML readiness report | Included | Visual workbench in Suite Migration Review |
| Solo local Work surface (Code, Plan, Strategy, Imported tool) | `handoff.json` export | Local workstation portal (`apps/portal`, prototype) |
| Persistent evidence archive & revocation tracking | Local `authority.json` declaration | Append-only evidence archive & tool-case records (prototype) |
| Local LoRA adapter training & reload verification | Not included (weights stay frozen) | Local CPU/opt-in GPU LoRA trainer + Rust verifier (prototype) |
| Stage-loss attribution (source -> adapted -> export -> device) | Single-stage replay | Full stage-boundary attribution & partitioned offline replicas (prototype) |
| Commercial migration assessment | Self-serve | Guided workflow migration assessment ([carryform.co](https://carryform.co/)) |

> Platform capabilities above reflect their current prototype status. Multi-host online serving and multi-tenant team approvals are not production-ready.

---

## Links

[File & command guide](WORKFLOW.md) Â· [Saved API adapters](SOURCES.md) Â· [CI gate template](.github/workflows/gate-example.yml) Â· [Changelog](CHANGELOG.md) Â· [Contribute](CONTRIBUTING.md) Â· [Carryform](https://carryform.co/)
