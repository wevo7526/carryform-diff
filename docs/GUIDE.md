# Carryform Local guide

[Quickstart](../README.md) · [Terminal](#terminal) · [Models](#local-models) · [Platform setup](#install-by-platform) · [CI](#use-in-ci)

## Terminal

From the checkout, run `python carryform_diff.py tui`. For the `carryform-diff` command, run `python -m pip install .` in a virtual environment first.

```text
/help
/hardware
/quit
```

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

Run these commands from the cloned repository. Choose the single install command that matches your hardware.

The JSONL decision comparator (`carryform_diff.py`) needs only Python 3.10+. To run local GGUF inference, install the `[local]` extra for your hardware:

### macOS (Apple Silicon / Metal)

```sh
uv venv --python 3.12
source .venv/bin/activate
CMAKE_ARGS="-DGGML_METAL=on" uv pip install ".[local]"
carryform-diff plan --device metal --kv-type q8
```

### Linux (CPU or NVIDIA CUDA)

```sh
uv venv --python 3.12
source .venv/bin/activate

# Choose one runtime. CPU
uv pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu ".[local]"

# Alternative for NVIDIA CUDA 12.x
uv pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 ".[local]"
carryform-diff plan --device auto --kv-type q8
```

### Windows (CPU or NVIDIA CUDA)

```powershell
uv venv --python 3.12
.venv\Scripts\Activate.ps1

# Choose one runtime. CPU
uv pip install --index https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary llama-cpp-python "llama-cpp-python==0.3.19" ".[local]"

# Alternative for NVIDIA CUDA 12.x
uv pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 ".[local]"
```

Optional Ed25519 bundle signing extra: `uv pip install ".[sign]"`.

---
