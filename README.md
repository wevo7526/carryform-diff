<h1 align="center"><img src="assets/banner.svg" width="100%" alt="Carryform Diff — Move a Claude tool to your laptop."></h1>

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
  <a href="SOURCES.md">API formats</a> &nbsp;·&nbsp;
  <a href="WORKFLOW.md">Your first migration</a> &nbsp;·&nbsp;
  <a href="#compare-candidates">Compare candidates</a> &nbsp;·&nbsp;
  <a href="LICENSE">MIT</a>
</p>

**Which requests can you take off a hosted API?** Carryform Diff runs a tool call on your CPU and shows which decisions changed. Compare a local model with saved responses, check both against human approvals and keep the recipe that works on your hardware.

You can remove the hosted records after evaluation. The fitted workflow runs without a provider key, a Carryform account or a network connection.

<img src="assets/pipeline.svg" width="100%" alt="Saved API call → local model → decision diff">

## Pick a workflow

<table>
<tr>
<td width="33%" valign="top">
<img src="assets/planning.svg" width="38" alt=""><br>
<strong><a href="WORKFLOW.md#planning">Planning</a></strong>
<p>Choose the next step for a CSV export and identify what blocks it.</p>
<code>--workflow planning</code>
</td>
<td width="33%" valign="top">
<img src="assets/coding.svg" width="38" alt=""><br>
<strong><a href="WORKFLOW.md#coding">Coding</a></strong>
<p>Review a Python limit check and choose a test for the exact boundary.</p>
<code>--workflow coding</code>
</td>
<td width="33%" valign="top">
<img src="assets/strategy.svg" width="38" alt=""><br>
<strong><a href="WORKFLOW.md#strategy">Strategy</a></strong>
<p>Decide whether to pause, pilot or expand based on evidence of repeat use.</p>
<code>--workflow strategy</code>
</td>
</tr>
</table>

These are small, editable examples of one structured decision. Diff accepts one required tool per request. It never executes the proposed action. The original incident extraction example remains the default.

## Quickstart

**Just want to see a diff?** Run `python carryform_diff.py --demo` from this checkout. The comparator needs Python 3.10+ and no extra packages.

**Want to run real inference?** Use the development checkout and [uv](https://docs.astral.sh/uv/). The v0.1.0 tag only compares files. We verified the CPU path on Windows x64 with AVX2 and Python 3.12.

```sh
uv venv --python 3.12
uv pip install --index https://abetlen.github.io/llama-cpp-python/whl/cpu --only-binary llama-cpp-python ".[local]"
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash.

### 1. Inspect the workflow and check RAM

```sh
carryform-diff init private/coding --workflow coding
carryform-diff map private/coding --cases
carryform-diff plan --context 1024
```

The example creates fictional Claude requests, responses and approvals. `map` validates the saved records without calling a provider. `plan` checks all three pinned models against the same available RAM. Continue only if `olmo2-1b-q4` fits. A memory estimate tells you which models to test. Replay tells you which decisions they get right.

### 2. Prepare one local model

```sh
carryform-diff fetch olmo2-1b-q4 private/olmo.gguf
carryform-diff fit private/coding olmo2-1b-q4 private/olmo.gguf --context 1024 --examples
```

`fetch` downloads and verifies a 936 MB GGUF from Ai2. Skip it if you already have the [pinned file](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/blob/62f8c199538474c3e33ed5d7e0580abd66686a27/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf). Everything after the download works offline. `fit` pins the model, runtime settings, tool schema and optional examples in `local.json`. It leaves the weights unchanged.

### 3. Run a new input and replay the old ones

```sh
carryform-diff run private/coding private/coding/new.txt
carryform-diff replay private/coding --save
```

The new input asks whether `return n < 20` allows **at most 20** uploads. The local model correctly proposed `use_less_equal` and `accept_limit`. The next three cases exposed why a single good answer is insufficient.

```diff
  claude-synthetic  5/6 fields
  olmo2-1b-q4       2/6 fields  1/3 exact cases

- LOST    exclusive / boundary_test
- LOST    exclusive / change
+ FIXED   inclusive / change
- LOST    unchanged / boundary_test
- LOST    unchanged / change

  HOLD - local errors remain
```

This is one development run with real local weights and a deliberately imperfect fictional baseline. `replay` exits **1** when any local field misses its approval. `--save` keeps a private `replay.json` for comparison. Use a fresh directory for a new trial.

## Bring your own material

| Saved input | Start here |
| --- | --- |
| Claude Messages · OpenAI or Azure OpenAI Chat Completions · Amazon Bedrock Converse · Google Vertex AI Gemini | [Map a saved function call](SOURCES.md) |
| A local text file, code snippet or product brief | [Define the decisions and allowed answers](WORKFLOW.md) |
| Already have approved answers and two sets of predictions? | [Compare three JSONL files](WORKFLOW.md#compare-existing-files) |

Use only records you have permission to retain and reuse. Declare the owner, permitted operations and expiry first. Keep examples, weights, recipes and reports in private local storage. Source answers are evidence of past behavior. A human decides what counts as correct.

## Compare candidates

Fit another candidate in a fresh directory against the same records and run `replay --save`. Supply each trial's allocated cost in cents and your hard limits. The following numbers illustrate the syntax.

```sh
carryform-diff optimize --trial private/base 100 --trial private/coding 150 --max-failure 0 --max-regression 0 --max-ms 10000 --max-peak-mib 2048
```

Diff excludes trials outside those limits, then ranks the rest by cost per correct, on-time result. It reports `hold` when no trial qualifies for further review. [How groups, timing and cost work](WORKFLOW.md#compare-trials).

| CPU target | Download | Evidence |
| --- | ---: | --- |
| `olmo2-1b-q4` | 936 MB | Ran on one laptop |
| `olmo2-1b-q8` | 1.58 GB | Metadata checked |
| `olmo2-7b-q4` | 4.47 GB | Metadata checked |

The [OLMo 2 family](https://allenai.org/olmo2) comes from [Seattle-based Ai2](https://allenai.org/about). Review [model terms](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) separately from the code license. The [target catalog](carryform_cpu.py) pins file revisions and hashes. A failed run never switches models.

## Project status

Development preview for single-turn CPU inference. No live account import, chat history migration, weight training, GPU serving or cluster deployment. This tool cannot recover a provider's private reasoning. Use an independent sample before moving real traffic.

[Contribute](CONTRIBUTING.md) · [File guide](WORKFLOW.md) · [Source adapters](SOURCES.md) · [Carryform](https://carryform.co/)
