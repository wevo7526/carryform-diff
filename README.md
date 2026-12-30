<div align="center">

# Carryform Diff

**See which decisions your new model broke.**

[Run the demo](#run-the-demo) · [Compare your runs](#compare-your-runs) · [Use in CI](#use-in-ci) · [MIT](LICENSE)

</div>

```diff
  CARRYFORM  /  DIFF
  before   7/8   87.5%
  after    7/8   87.5%

- LOST    ticket-01  /  close
+ FIXED   ticket-02  /  team

  6 kept   1 lost   1 fixed   0 missed
```

**Same score. One customer’s ticket just got closed by mistake.**

In this example, the new model sends a billing question to the right team. It also closes a return that should stay open. Average accuracy hides the trade. Carryform Diff shows both changes and can stop the merge.

## Run the demo

One Python file. Zero runtime dependencies. Your model can be offline.

```sh
git clone https://github.com/wevo7526/carryform-diff.git
cd carryform-diff
python carryform_diff.py --demo --play
```

Already have [uv](https://docs.astral.sh/uv/)? Try the tagged demo in one command.

```sh
uvx --from git+https://github.com/wevo7526/carryform-diff@v0.1.0 carryform-diff --demo --play
```

The built-in example uses four fictional tickets. The demo always exits successfully. Use Python 3.10 or newer.

## Compare your runs

Export three UTF-8 JSONL files. One row per case. Put the same opaque IDs in all three files. Row order doesn't matter.

**`approved.jsonl`** · What a reviewer decided

```jsonl
{"id":"ticket-01","fields":{"team":"returns","close":false}}
{"id":"ticket-02","fields":{"team":"billing","close":true}}
```

**`before.jsonl`** · What the current model returned

```jsonl
{"id":"ticket-01","fields":{"team":"returns","close":false}}
{"id":"ticket-02","fields":{"team":"support","close":true}}
```

**`after.jsonl`** · What the replacement returned

```jsonl
{"id":"ticket-02","fields":{"team":"billing","close":true}}
{"id":"ticket-01","fields":{"team":"returns","close":true}}
```

```sh
python carryform_diff.py approved.jsonl before.jsonl after.jsonl
```

This two-ticket excerpt scores 3/4 on both runs and exits with code 1. Try changing the first ticket's new `close` value to `false` and run it again.

| Before | After | Diff |
| --- | --- | --- |
| Correct | Wrong | **Lost** · investigate before shipping |
| Wrong | Correct | **Fixed** · a previous error is gone |
| Correct | Correct | **Kept** |
| Wrong | Wrong | **Missed** · still wrong, even if the wrong answer changed |

## Use in CI

Run this step wherever your team already evaluates models. Keep private files on a runner you control.

```sh
python carryform_diff.py approved.jsonl before.jsonl after.jsonl --json > diff.json
```

| Exit | Meaning |
| --- | --- |
| `0` | No new field errors |
| `1` | At least one regression. Add `--strict` to fail on any remaining error. |
| `2` | Bad input or incompatible cases. Fix the files before comparing. |

The terminal shows the first 30 changes. JSON includes every change. Set `NO_COLOR=1` to disable color.

<details>
<summary><strong>What counts as a match?</strong></summary>

Each approved top-level field counts once. Object key order is ignored. Array order, capitalization and JSON value types matter. Python parses JSON numbers, so use strings for exact financial amounts or high-precision identifiers. An absent field misses even when the approved value is null. A missing case, duplicate key, repeated ID or unexpected top-level field stops the comparison.

Use short IDs and field names beginning with an ASCII letter or digit. The remaining characters may also include dots, dashes and underscores. Maximum length is 96 characters. Approved rows need at least one field. A run may supply an empty object if every field is missing.

Diff compares recorded outputs. It cannot judge free-form text, establish statistical significance or decide whether a build is safe to release. Use the same inputs and conditions for both runs. With stochastic outputs, compare matched draws and investigate variation separately.

</details>

<details>
<summary><strong>What leaves my machine?</strong></summary>

The comparator reads the files locally and makes no network calls. Installation may download code. Output includes IDs, field names, counts and change types. Keep personal data out of IDs and field names. Do not attach customer files to issues. Use synthetic examples for bug reports.

</details>

---

Run the tests with `python -m unittest -v`. Contributions that make a real regression easier to spot are welcome.

[Carryform](https://carryform.co/) · Bring your AI in-house.
