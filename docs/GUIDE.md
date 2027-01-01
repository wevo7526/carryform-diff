# Carryform Local guide

[Quickstart](../README.md) · [Terminal](#terminal) · [Models](#local-models) · [Platform setup](#install-by-platform) · [CI](#use-in-ci)

## Terminal

From the checkout, run `python carryform_diff.py tui`. For the `carryform-diff` command, run `python -m pip install .` in a virtual environment first.

```text
/help
/hardware
/quit
```

### Interactive editor

A normal package install includes prompt-toolkit. Enter submits, Alt+Enter or Ctrl+J adds a line, and Tab completes an item. Use Ctrl+Space for choices, Escape to dismiss, Ctrl+R to search recent entries, and Ctrl+C to interrupt. F2 prepares `/status` and F3 prepares `/diff` at an empty prompt. Neither submits anything. Enter a pairing code only at the separate hidden prompt. Up to 60 short commands and prompts stay in memory during the session. The terminal itself may keep scrollback. Companion retains submitted jobs according to its local policy.

`/models` lists installed targets and shows saved per-step choices. `/workflow` refreshes available names for completion. Selecting a name uses the recorded sequence. Neither the editor nor completion submits requests while typing. The status line reflects the last observed model or the repository pin. Use `/status` to refresh the worker state outside a repository. In a repository, `/status` describes the selection.

Use `carryform-diff tui --plain` in a basic console. Redirected input, missing editor dependencies and dumb terminals use line input. In a trusted checkout, type `@` at the start of a line to search the eligible tracked paths. Submit one selection per line. `@src/app.py:5-12` means `/add src/app.py:5-12`. It does not run a model. Review the selection with `/context` before submitting a task.

Use `/changes` to see totals and `/diff PATH` to review one file. `/discard PATH` drops only that pending edit and invalidates the prior review. Run the full `/diff` before applying the remaining batch. The tool never runs model-suggested commands.

With a [fitted recipe](#local-models), start `carryform-diff tui private/coding`. Use `/load` to keep the model in memory, enter a task, inspect its proposal, then `/save proposal.json` or `/unload`. The terminal never executes a proposal. Use `/replay` to test the original recipe settings. Session overrides are excluded.

### Work with a repository

Start `carryform-diff tui --repo .` in a trusted Git checkout. Browse the working tree and choose what the model can read. For example, use these commands with your own tracked paths.

```text
/tree src
/map
/find calculate_total
/read src/cart.py:4-20
/add src/cart.py:4-20
/add tests/test_cart.py
/context
/connect
/plan How should we handle an empty cart?
/implement Return zero for empty carts and cover it in tests
/diff
/check
/review
/apply
```

Each selected file gets one proposal with the other selections as references. Use `/edit src/cart.py :: handle empty carts` for one target. Keep selections small. Paired edits use Python and require a loaded model. For other languages, start directly with an existing verified GGUF and the local extra, e.g. `carryform-diff tui --repo . --model models/olmo.gguf --target olmo2-1b-q4`. Direct mode uses CPU and a 2,048-token context. Without a model, `/replace old_name => new_name` stages a literal substitution across all selections.

Only use permitted text. Tracked files can include secrets even after filename filters. Search covers eligible tracked UTF-8 files up to 512 KiB. Paired requests include selected paths and text in local Companion history. Inspect every change. Only Python and JSON get syntax checks. Run project tests separately. `/apply` rewrites reviewed files on disk without staging them in Git. It checks for changed files and attempts rollback if a write fails. Avoid concurrent edits. Keep backups. `/undo` reverses the last batch in the current session if still unchanged. `/discard` clears proposals. `/leave` returns to workflows.

To run a saved local workflow on the current selection, use `/connect`, then `/workflow` to list workflows. Use `/workflow NAME` to inspect the model, inputs and tools for each step. `/run Check the proposed change` sends that instruction and the selected ranges, including pending changes, to Companion. The result is a draft in local history. No file is written. Plain text still starts a plan.

### Code with Companion

With Companion running, use `carryform-diff tui --code example.py` and enter a fresh pairing code at the hidden prompt. Inside a paired session use `/code example.py`. Each edit streams a draft and shows the validated patch.

```text
/review Check the boundary condition
Handle an empty list without changing the function signature
/diff
/accept
/status
```

`/accept` saves a Companion revision and uses it for the next turn. `/discard` keeps the previous source. Use `/history` and `/resume ID` to reopen a Python edit. The file on disk stays untouched. Export with `/save NEW_PATH`. The terminal never executes generated code.

<details>
<summary>Pair with Carryform Companion (optional preview)</summary>

The standalone CLI works without Companion. If you have access to the [Carryform workspace](https://carryform.co/) and the separate Companion preview, run `/connect` and enter a fresh code at the hidden prompt. Each terminal or browser tab needs its own code. The terminal connects to `127.0.0.1:3479`.

Use `/workflow` to list installed workflows, `/workflow NAME` to select one and `/files NAME` to attach a workspace file. Enter a task or use `/paste` for multiple lines. Review with `/history` and `/show ID` before using `/save`. Each workflow runs all its listed steps. Hardware changes affect paired clients. Only use permitted data. Task history follows the local retention policy and text may remain in terminal scrollback.
</details>

## Local models

Install the optional [local runtime](#install-by-platform) first. Check the hardware plan before fetching weights. The download command checks the file size and SHA-256 against a pinned revision. Each model has its own terms.

| Target | Publisher | Download | License |
| --- | --- | ---: | --- |
| `olmo2-1b-q4` | Ai2 | 936 MB | Apache-2.0 |
| `olmo2-1b-q8` | Ai2 | 1.58 GB | Apache-2.0 |
| `olmo2-7b-q4` | Ai2 | 4.47 GB | Apache-2.0 |
| `granite33-2b-q4` | IBM | 1.55 GB | Apache-2.0 |

Try the built-in Python boundary check on a CPU. Use a fresh output folder. A replay can fail even when the model fits.

```sh
carryform-diff plan granite33-2b-q4 --device cpu --context 1024 --kv-type q8
carryform-diff fetch granite33-2b-q4 private/granite.gguf
carryform-diff init private/coding --workflow coding
carryform-diff fit private/coding granite33-2b-q4 private/granite.gguf --device cpu --context 1024 --kv-type q8
carryform-diff replay private/coding --save --html private/readiness.html
```

Read the field-level differences in the report. A passing starter case only covers that fixture. Check untouched examples from your own workflow before switching. See the [workflow guide](WORKFLOW.md) for planning and strategy examples, limits and exit codes.

## Saved API calls

[Import formats](SOURCES.md) cover Anthropic Messages, OpenAI and Azure Chat Completions, Bedrock Converse and Vertex Gemini. Start with an authorized export. Keep the originals and generated reports private. Review text for credentials and customer data before import.

```sh
carryform-diff import saved.jsonl private/review --owner example-team --retain-days 7
carryform-diff review private/review
```

Choose an owner and a retention period you have permission to use. Review the expected decisions before [fitting the model and replaying cases](WORKFLOW.md#3-plan-fetch-and-fit). The optional capture proxy forwards live requests upstream and requires separate permission.

## Use in CI

Prepare three JSONL files with matching IDs. Each line follows this shape.

```json
{"id":"ticket-01","fields":{"close":false,"team":"billing"}}
```

```sh
carryform-diff approved.jsonl before.jsonl after.jsonl --html readiness.html --md readiness.md
```

Exit code `1` flags a newly lost field. Add `--strict` to fail on any remaining error. Missing keys differ from explicit `null`. [View the GitHub Actions example](../.github/workflows/gate-example.yml).

## Install by platform

Use the cloned repository. Only the local inference extra requires a managed server.

The JSONL decision comparator (`carryform_diff.py`) needs only Python 3.10+. To run local GGUF inference, install the `[local]` extra for your hardware:

### Isolated Windows x64 CPU runtime

Install the local extra with Python 3.12 and extract the
[approved CPU archive](https://github.com/ggml-org/llama.cpp/releases/download/b13876/llama-b13876-bin-win-cpu-x64.zip)
into a trusted local directory. The archive SHA-256 is
`f9ee04668118a060b0241e739dcd237df5a3deb3b9b4a1397f13be7da133c01e`.
Keep the DLLs together. Set `CARRYFORM_LLAMA_SERVER` to the full path of `llama-server.exe`.
Run `carryform-diff plan --device cpu --kv-type q8` and fit a fresh recipe.
Old binding recipes cannot run under a different runtime. No executable or model is downloaded on load.

Use the matching Rust supervisor from the reviewed source checkout. Keep Cargo.lock.
For a development build in PowerShell, use a trusted local Rust toolchain and cached crates.

```powershell
cargo build --manifest-path native/Cargo.toml --release --locked --offline
$env:CARRYFORM_SUPERVISOR = (Resolve-Path native/target/release/carryform-supervisor.exe).Path
$env:CARRYFORM_SUPERVISOR_SHA256 = (Get-FileHash -LiteralPath $env:CARRYFORM_SUPERVISOR).Hash
```

Record the hash at build time and verify against that record on later starts. Computing a
new pin from an untrusted executable gives no assurance. Companion supplies its own copy.
Run as a standard user. The Windows GGUF backend accepts only the reviewed CPU bundle.
The Rust process hashes private copies of the model and server and starts one no-capability
AppContainer using a local Unix-domain socket. Allow temporary disk space for another
copy of the weights. The next launch reclaims abandoned staging leases. The header reader
has a restricted token and a job limit. Use trusted files and programs.
The loopback compatibility endpoint remains unpinned and cannot run an audited replay.

### Optional private cache

Pass `--kv-cache-mib N` to fit only with explicit permission to retain prompt state.
The default is zero. Choose 1 through 16384 for a managed GGUF or MLX installation.
`kv_cache` may contain sensitive plaintext information. Restrict the profile to its owner.
The store checks the profile, expiry, release, key and digest and evicts oldest slots by
last use. Expiry is checked during access. No background service erases inactive profiles.
Stop workers and run `carryform-diff purge-kv ROOT` at revocation or expiry even if
reopening a recipe is forbidden. This removes cache entries only. Audit uses fresh state
and disables speculative decoding. A cache hit still runs one generation.

### Native accelerator development

Use a provisioned, isolated Python 3.12 environment on Apple Silicon (MLX) or Linux
CUDA/ROCm (vLLM). Linux requires bubblewrap with working user, PID and network namespaces,
Landlock ABI 3 and libseccomp. macOS requires sandbox-exec and Metal. Installations are
operator managed. No drivers, model files or optional ML frameworks come with this client.
The adapters are experimental. Device and kernel verification requires the physical host.

Use `carryform-diff fit ROOT mlx RELEASE.json --backend mlx` or replace both occurrences
of `mlx` with `vllm`. Place a flat `weights` directory beside RELEASE.json. Include
config.json, tokenizer_config.json, safetensors and all required tokenizer assets.
Symlinks, extra files and executable model code are excluded. Authorize the snapshot
and inputs before use. The JSON object has these required properties.

| Key | Value |
| --- | --- |
| format, backend | `carryform.engine/1`, either `mlx` or `vllm` |
| files | Map every filename inside weights to its lowercase SHA-256 |
| version, decoder_version | Exact installed mlx-lm or vllm version and exact decoder version |
| decoder, reasoning | `xgrammar` and a boolean. Non-reasoning vLLM can also select `llguidance` |
| context, speculative_mode | 512 through 131072 and `none`. vLLM can request `ngram` or same-checkpoint `mtp` |
| device, precision, kernel, kv_type for MLX | `metal`, float16, bfloat16, q4 or q8, kernel `metal`, KV `auto` |
| device, precision, kernel, kv_type for vLLM | `cuda` or `rocm`, float16 or bfloat16 with `dense`, or nvfp4 or mxfp4 with an exact native kernel class. Use fp8 or auto for KV |

TurboQuant experiments (`turboquant_k8v4`, `turboquant_k3v4_nc`) also require
`comparison_sha256` for adjacent comparison.json. Supply baseline_kv (fp8 or float16),
candidate_kv, weights (canonical digest of files), reviewer, accepted true, and nonempty
approved, baseline and candidate field maps keyed by case ID. A lost or missed field blocks
the experiment. Review these records independently. The pin alone cannot establish truth.

For a bounded CUDA evaluation, first save a greedy vLLM `replay --audit` with speculation
off. Create a fresh release with `lmcache_mp` containing version, ram_gib, disk_mib and
canaries (the audited report's recompute_canaries map). Refit. Only those exact inputs
can run. No output leaves the adapter until its digest matches full recomputation. The
MP sidecar is inside the worker namespace. Set disk_mib to zero for memory only. L2 is
temporary and collected between requests. Budget for transient overshoot during writes.
A network service outside the worker, cache substitution and speculative audit are forbidden.

The built-in incident task with `--cite recovery` now constrains explicit production
status and its citation from the input alone. Report it as rule-assisted. Ambiguity,
contradiction and other tool contracts retain their general model schema.

Optional Ed25519 bundle signing extra: `uv pip install ".[sign]"`.

---

### Model inventory

The managed server runs only an explicit local file whose size and SHA-256 match the selected entry.
The catalog includes single-file LFS pins from
[OLMo 3](https://huggingface.co/unsloth/Olmo-3-7B-Instruct-GGUF/tree/a2a9ae53f5a95087616b3f45ca96e9d2631344ee),
[Granite 3.3](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct-GGUF/tree/e40e9dd739c7be00fa965c16ce167088190ce114),
Granite 4 [Micro](https://huggingface.co/ibm-granite/granite-4.0-h-micro-GGUF/tree/4a3531463f3d8d2294ee6f629e2f691f15f8f5c3),
[Tiny](https://huggingface.co/ibm-granite/granite-4.0-h-tiny-GGUF/tree/240a43d5efe7bdcfa4205b0019bb95e4cc6e5315) and
[Small](https://huggingface.co/ibm-granite/granite-4.0-h-small-GGUF/tree/6522095069a86fc3186b8632850e4373dd850cac),
and [gpt-oss](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/tree/f59990363fbbb67f01bce03e5e7bf0929e3e320b).
These additional entries have no local execution results. Verify authority, converter provenance, memory,
template handling and expected behavior independently. Architecture estimates can be wrong.
Granite 4 budgets four attention layers plus a provisional recurrent-state allowance.
Gemma 4 mixed-width attention and Mistral Small 4 split files remain inventory only.
