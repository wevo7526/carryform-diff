# Contributing to Carryform Local

Keep `main` as the default branch. Start feature branches from `origin/dev` and open PRs with `gh pr create --base dev`. Promote reviewed changes with a separate PR from this repository's `dev` to `main`. Use a merge commit for promotion to preserve the shared history.

Start with a small reproducible case. Use invented inputs, short opaque IDs and a human-reviewed expected result. Never include actual provider logs, credentials, customer information, model files or local recipes in issues or patches.

Run `python -m unittest -v` and `python carryform_diff.py --demo` from the checkout. Contract tests require only the Python standard library. For an adapter change include one valid saved call, a rejection case and a link to the provider's format. For a runtime change document the exact target, processor, context, settings and failures separately. Do not download weights in CI.

Preserve one explicitly selected local target and the distinction between source output, human approval and execution error. Keep example data separate from claims about real migrations.

## Repository layout

- `src/carryform_diff.py` compares decisions and dispatches CLI subcommands. The small root launcher keeps the checkout command working.
- `src/carryform_tui.py` owns the interactive session. `src/carryform_terminal/` separates local pairing, recipe execution and output formatting. Repository edits live in `src/carryform_repo.py`.
- `src/carryform_fonts/` contains the offline report fonts and licenses.
- `tests/` contains the standard library checks. Run a single group with `python -m unittest tests.test_tui`.
- `docs/` contains the terminal, model, migration and import guides.
