#!/usr/bin/env python3
"""Find field regressions between two JSONL runs against the same approved answers."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
from time import sleep

VERSION = "0.2.0.dev0"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
MISSING = object()
_LOCAL_COMMANDS = frozenset((
    "init", "map", "plan", "fetch", "fit", "replay", "run",
    "optimize", "handoff", "import", "review", "proxy", "export-bundle", "bench", "purge-kv",
))


def unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate key")
        result[name] = value
    return result


def reject(value):
    raise ValueError("non-finite number")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate(value, depth=0):
    if depth > 64:
        raise RecursionError("nesting limit exceeded")
    kind = type(value)
    if kind is str or kind is int or kind is bool or value is None:
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return
    if kind is list:
        nxt = depth + 1
        for item in value:
            _validate(item, nxt)
        return
    if kind is dict:
        nxt = depth + 1
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError("expected string key")
            _validate(v, nxt)
        return
    raise ValueError("unsupported JSON value")


def _exact_equal(a, b):
    if a is b:
        return True
    kind = type(a)
    if kind is not type(b):
        return False
    if kind is str or kind is int or kind is bool or a is None:
        return a == b
    if kind is float:
        return a == b and (a != 0.0 or math.copysign(1.0, a) == math.copysign(1.0, b))
    if kind is list:
        if len(a) != len(b):
            return False
        for x, y in zip(a, b):
            if not _exact_equal(x, y):
                return False
        return True
    if kind is dict:
        if len(a) != len(b) or a.keys() != b.keys():
            return False
        for k, v in a.items():
            if not _exact_equal(v, b[k]):
                return False
        return True
    return encode(a) == encode(b)


def read(path, label):
    rows = {}
    loads = json.loads
    fullmatch = NAME.fullmatch
    require_fields = label == "approved"
    with path.open(encoding="utf-8-sig", buffering=65536) as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = loads(raw, object_pairs_hook=unique, parse_constant=reject)
                if type(row) is not dict or len(row) != 2 or "id" not in row or "fields" not in row:
                    raise ValueError
                uid, fields = row["id"], row["fields"]
                if type(uid) is not str or not fullmatch(uid) or uid in rows:
                    raise ValueError
                if type(fields) is not dict or (require_fields and not fields):
                    raise ValueError
                for k, v in fields.items():
                    if not fullmatch(k):
                        raise ValueError
                    _validate(v)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{label} line {line}: check id, fields and duplicate keys") from exc
            rows[uid] = fields
    if not rows:
        raise ValueError(f"{label} has no rows")
    return rows


def same(a, b):
    return a is not MISSING and _exact_equal(a, b)


def compare(approved, before, after):
    """Count each approved field once. Never let a gain cancel a loss."""
    approved_keys = approved.keys()
    for name, run in (("before", before), ("after", after)):
        if run.keys() != approved_keys:
            raise ValueError(f"{name} case IDs differ from approved cases")
        for key, expected in approved.items():
            if not run[key].keys() <= expected.keys():
                raise ValueError(f"{name} has unexpected fields")
    kept = lost = fixed = missed = 0
    changes = []
    append_change = changes.append
    missing = MISSING
    for key in sorted(approved):
        exp_row = approved[key]
        bef_row = before[key]
        aft_row = after[key]
        for field in sorted(exp_row):
            expected = exp_row[field]
            a = bef_row.get(field, missing)
            b = aft_row.get(field, missing)
            a_ok = a is not missing and _exact_equal(a, expected)
            b_ok = b is not missing and _exact_equal(b, expected)
            if a_ok:
                if b_ok:
                    kept += 1
                else:
                    lost += 1
                    append_change({"id": key, "field": field, "change": "lost"})
            elif b_ok:
                fixed += 1
                append_change({"id": key, "field": field, "change": "fixed"})
            else:
                missed += 1
                append_change({"id": key, "field": field, "change": "missed"})
    counts = {"kept": kept, "lost": lost, "fixed": fixed, "missed": missed}
    return {
        "cases": len(approved),
        "fields": kept + lost + fixed + missed,
        "before": kept + lost,
        "after": kept + fixed,
        "counts": counts,
        "changes": changes,
    }


def demo():
    approved = {
        "ticket-01": {"team": "returns", "close": False},
        "ticket-02": {"team": "billing", "close": True},
        "ticket-03": {"team": "accounts", "close": False},
        "ticket-04": {"team": "support", "close": True},
    }
    before = {**approved, "ticket-02": {"team": "support", "close": True}}
    after = {**approved, "ticket-01": {"team": "returns", "close": True}}
    return approved, before, after


def render(result, play=False):
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ and os.getenv("TERM") != "dumb"

    def emit(line, style="0", pause=0):
        if play and sys.stdout.isatty():
            sleep(pause)
        print(f"\033[{style}m{line}\033[0m" if color else line, flush=True)

    total = result["fields"]
    emit("  CARRYFORM  /  LOCAL", "1;36")
    for label in ("before", "after"):
        n = result[label]
        emit(f"  {label:6}   {n}/{total}   {100*n/total:.1f}%", "1", .5)
    emit("", pause=.6)
    styles = {"lost": ("- LOST ", "1;31"), "fixed": ("+ FIXED", "1;32"), "missed": ("! MISS ", "33")}
    for row in result["changes"][:30]:
        label, style = styles[row["change"]]
        emit(f"  {label}   {row['id']}  /  {row['field']}", style, .45)
    if len(result["changes"]) > 30:
        emit("  Showing 30 changes. Use --json for all.")
    c = result["counts"]
    emit(f"\n  {c['kept']} kept   {c['lost']} lost   {c['fixed']} fixed   {c['missed']} missed", "1", .5)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "tui" and not Path(argv[0]).is_file():
        from carryform_tui import main as terminal
        return terminal(argv[1:])
    if argv and argv[0] in _LOCAL_COMMANDS and not Path(argv[0]).is_file():
        from carryform_local import local_main
        return local_main(argv)
    parser = argparse.ArgumentParser(
        description="Migrate hosted tool calls to local hardware and measure which decisions change.",
        epilog=(
            "Local migration commands: tui, init, import, review, map, plan, fetch, fit, replay, "
            "optimize, run, handoff, export-bundle, proxy, bench, purge-kv. Try 'init --help'."
        ),
    )
    parser.add_argument("files", nargs="*", type=Path, metavar="FILE", help="approved, before, after (JSONL)")
    parser.add_argument("--demo", action="store_true", help="run a built-in example")
    parser.add_argument("--play", action="store_true", help="reveal the demo in a terminal")
    parser.add_argument("--json", action="store_true", help="print the complete machine-readable diff")
    parser.add_argument("--strict", action="store_true", help="also fail if any previous errors remain")
    parser.add_argument("--html", type=Path, help="write a standalone offline HTML readiness report")
    parser.add_argument("--md", type=Path, help="write a Markdown readiness report")
    parser.add_argument("--version", action="version", version=VERSION)
    args = parser.parse_args(argv)
    if args.play and (not args.demo or args.json):
        parser.error("--play requires --demo and text output")
    if len(args.files) != (0 if args.demo else 3):
        parser.error("pass --demo or three files in order: approved, before, after")
    try:
        runs = demo() if args.demo else [read(p, tag) for p, tag in
                                        zip(args.files, ("approved", "before", "after"))]
        result = compare(*runs)
    except (OSError, UnicodeError):
        print("Cannot read input. Use local UTF-8 JSONL files.", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"Invalid input: {exc}", file=sys.stderr)
        return 2
    if args.html or args.md:
        from carryform_report import write_diff_reports
        write_diff_reports(result, html_path=args.html, md_path=args.md)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        render(result, args.play)
    failed = result["counts"]["lost"] or (args.strict and result["counts"]["missed"])
    return 0 if args.demo else int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
