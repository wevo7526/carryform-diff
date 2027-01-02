<h1 align="center"><img src="assets/banner.svg" width="100%" alt="Carryform Local — Bring your AI in house."></h1>

<p align="center">
  <a href="https://github.com/wevo7526/carryform-diff/actions/workflows/check.yml"><img alt="Windows and Linux checks" src="https://github.com/wevo7526/carryform-diff/actions/workflows/check.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-084732"></a>
  <img alt="Python 3.10 or later" src="https://img.shields.io/badge/python-3.10%2B-084732">
</p>

**Which decisions will break when you change models?** Carryform Local checks two sets of answers against the ones your team approved. See each regression, run a local model on your hardware, and block a change in CI.

[Quickstart](#quickstart) · [Terminal](#terminal) · [Models](docs/GUIDE.md#local-models) · [Import](docs/SOURCES.md) · [CI](docs/GUIDE.md#use-in-ci) · [Contributing](CONTRIBUTING.md)

## Quickstart

Run the example with Python 3.10 or later. The comparison needs only the standard library. No account, model download or API key is required.

```sh
git clone https://github.com/wevo7526/carryform-diff.git
cd carryform-diff
python carryform_diff.py --demo
```

```text
  before   7/8   87.5%
  after    7/8   87.5%

  - LOST    ticket-01  /  close
  + FIXED   ticket-02  /  team

  6 kept   1 lost   1 fixed   0 missed
```

Both runs scored 87.5%. The new model fixed the team assignment and broke the decision to close a ticket. Carryform flags that loss even when the total score stays flat.

<img src="assets/pipeline.svg" width="100%" alt="Compare saved decisions with a local model against approved answers">

## Terminal

Install from the checkout in a virtual environment. Open the TUI inside a trusted Git repository.

```sh
python -m pip install .
carryform-diff tui --repo .
```

Run `carryform-diff tui` without a checkout to start in Local. Type `/` to browse commands and `@filename` in a repository to select tracked text. Tab completes a suggestion. Alt+Enter adds a line. Prompt history stays in this process. Use `--plain` for basic input.

Start with `/tree`, `/map` and `/find`. Select files with `/add` and check exactly what you selected with `/context`. Review changes with `/diff` and `/check` before `/apply`. Run project tests separately.

### Work with a repository

[Follow a complete edit](docs/GUIDE.md#work-with-a-repository) using a verified local model, or stage a literal replacement without a model. Companion pairing is optional. It uses a fresh code and keeps a local task history. Only select files you have permission to share with the model.

## Guides

| I want to | Start here |
| --- | --- |
| Try the terminal and connect Companion | [Terminal commands](docs/GUIDE.md#terminal) |
| Choose a model for my hardware | [Local models](docs/GUIDE.md#local-models) · [Platform setup](docs/GUIDE.md#install-by-platform) |
| Bring in authorized examples | [Supported formats](docs/SOURCES.md) · [Workflow guide](docs/WORKFLOW.md) |
| Stop a regression in CI | [Compare three JSONL files](docs/GUIDE.md#use-in-ci) · [GitHub Actions](.github/workflows/gate-example.yml) |

## Contributing

The CLI and runtime are in [src](src), the terminal components in [carryform_terminal](src/carryform_terminal), and the test suite in [tests](tests). Run `python -m unittest -v` from the checkout.

## Validate a Brain export

Run `carryform-brain-validate archive.zip --sha256 <trusted-digest>` on an authorized export. The [offline validator](docs/BRAIN_EXPORT.md) checks the manifest, evidence links, graph and correction history. It prints counts and keeps the contents local.

## Project

[MIT license](LICENSE) · [Changelog](CHANGELOG.md) · [Contribute](CONTRIBUTING.md) · [Report a bug](https://github.com/wevo7526/carryform-diff/issues/new/choose) · [Carryform](https://carryform.co/)

For public reports include the command, version and a fictional reproducer. Keep logs, access tokens, model files, pairing codes and private data out of issues.
