#!/usr/bin/env python3
"""Find field regressions between two JSONL runs against the same approved answers."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from time import sleep

VERSION = "0.2.0.dev0"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
MISSING = object()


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


def read(path, label):
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw, object_pairs_hook=unique, parse_constant=reject)
                if type(row) is not dict or row.keys() != {"id", "fields"}:
                    raise ValueError
                uid, fields = row["id"], row["fields"]
                if not isinstance(uid, str) or not NAME.fullmatch(uid) or uid in rows:
                    raise ValueError
                if type(fields) is not dict or (label == "approved" and not fields):
                    raise ValueError
                if not all(NAME.fullmatch(k) for k in fields):
                    raise ValueError
                encode(fields)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{label} line {line}: check id, fields and duplicate keys") from exc
            rows[uid] = fields
    if not rows:
        raise ValueError(f"{label} has no rows")
    return rows


def same(a, b):
    return a is not MISSING and encode(a) == encode(b)


def compare(approved, before, after):
    """Count each approved field once. Never let a gain cancel a loss."""
    for name, run in (("before", before), ("after", after)):
        if run.keys() != approved.keys():
            raise ValueError(f"{name} case IDs differ from approved cases")
        if any(run[key].keys() - expected.keys() for key, expected in approved.items()):
            raise ValueError(f"{name} has unexpected fields")
    counts = dict(kept=0, lost=0, fixed=0, missed=0)
    changes = []
    for key in sorted(approved):
        for field, expected in sorted(approved[key].items()):
            a = before[key].get(field, MISSING)
            b = after[key].get(field, MISSING)
            if same(a, expected):
                kind = "kept" if same(b, expected) else "lost"
            else:
                kind = "fixed" if same(b, expected) else "missed"
            counts[kind] += 1
            if kind != "kept":
                changes.append({"id": key, "field": field, "change": kind})
    return {"cases": len(approved), "fields": sum(counts.values()),
            "before": counts["kept"] + counts["lost"],
            "after": counts["kept"] + counts["fixed"],
            "counts": counts, "changes": changes}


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
    emit("  CARRYFORM  /  DIFF", "1;36")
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
    if argv and argv[0] in ("init", "map", "plan", "fetch", "fit", "replay", "run", "optimize") and not Path(argv[0]).is_file():
        from carryform_local import local_main
        return local_main(argv)
    parser = argparse.ArgumentParser(
        description="Move a hosted tool call to your CPU, or compare recorded JSONL files.",
        epilog="Local workflow: init, map, plan, fetch, fit, replay, optimize, run. Try 'init --help'.",
    )
    parser.add_argument("files", nargs="*", type=Path, metavar="FILE", help="approved, before, after (JSONL)")
    parser.add_argument("--demo", action="store_true", help="run a built-in example")
    parser.add_argument("--play", action="store_true", help="reveal the demo in a terminal")
    parser.add_argument("--json", action="store_true", help="print the complete machine-readable diff")
    parser.add_argument("--strict", action="store_true", help="also fail if any previous errors remain")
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
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        render(result, args.play)
    failed = result["counts"]["lost"] or (args.strict and result["counts"]["missed"])
    return 0 if args.demo else int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
