"""Compile one hosted tool definition into a reusable offline CPU recipe."""
import argparse
import hashlib
import json
import os
import secrets
from pathlib import Path
import sys
from time import perf_counter

import carryform_cpu as cpu
import carryform_tool as tool
import carryform_sources as sources
import carryform_trials as trials
from carryform_starters import STARTERS
from carryform_diff import VERSION, compare


def arguments(argv):
    parser = argparse.ArgumentParser(prog="carryform-diff", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    init = commands.add_parser("init", help="create an isolated fictional workflow")
    init.add_argument("root", type=Path)
    sample = init.add_mutually_exclusive_group()
    sample.add_argument("--blank", action="store_true", help="only create an empty authority record")
    sample.add_argument("--workflow", choices=["incident", *STARTERS], default="incident")
    mapping = commands.add_parser("map", help="inspect the local mapping of a saved API request")
    mapping.add_argument("--cases", action="store_true", help="also validate paired records and approvals")
    plan = commands.add_parser("plan", help="estimate a CPU fit before downloading")
    fetch = commands.add_parser("fetch", help="download and check one Ai2 GGUF (online)")
    fit = commands.add_parser("fit", help="pin a CPU profile, tool and optional examples")
    replay = commands.add_parser("replay", help="compare saved hosted responses with local calls")
    replay.add_argument("--save", action="store_true", help="save a private replay.json for comparison")
    optimize = commands.add_parser("optimize", help="screen matched development trials against hard limits")
    optimize.add_argument("--trial", nargs=2, action="append", required=True, metavar=("ROOT", "COST_CENTS"))
    for option in ("max-failure", "max-regression", "max-ms", "max-peak-mib"):
        optimize.add_argument("--" + option, type=float, required=True)
    run = commands.add_parser("run", help="propose one local tool call from new text")
    for cmd in (mapping, fit, replay, run):
        cmd.add_argument("root", type=Path, help="workflow directory")
    for cmd in (mapping, fit):
        cmd.add_argument("--provider", choices=sources.PROVIDERS, default="anthropic")
    plan.add_argument("target", nargs="?", choices=cpu.TARGETS,
                      help="omit to check every pinned model against the same RAM snapshot")
    for cmd in (fetch, fit):
        cmd.add_argument("target", choices=cpu.TARGETS)
    for cmd in (fetch, fit):
        cmd.add_argument("model", type=Path, help="local GGUF path")
    for cmd in (plan, fit):
        cmd.add_argument("--budget-mib", type=int, help="cap the estimated process memory")
        cmd.add_argument("--context", type=int, choices=(512, 1024, 2048, 4096))
        cmd.add_argument("--threads", type=int)
    fit.add_argument("--examples", action="store_true", help="embed approved examples.jsonl in local.json")
    fit.add_argument("--temperature", type=float, default=0, help="0 for greedy or up to 2 for sampling")
    fit.add_argument("--cite", metavar="FIELD", help="require one evidence line unless FIELD is unknown")
    run.add_argument("input", type=Path, help="UTF-8 text file, or - for stdin")
    for cmd in (init, mapping, plan, fetch, fit, replay, optimize, run):
        cmd.add_argument("--json", action="store_true", help="emit machine-readable output")
    return parser.parse_args(argv)


def fingerprint(body):
    # Field order affects both grammar and prompts, so preserve it.
    return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def local_path(path):
    if str(path).startswith(("//", "\\\\")):
        raise ValueError("use a local filesystem")
    return path


def settings(args):
    return cpu.plan(args.target, *cpu.host(), args.budget_mib, args.context, args.threads)


def open_engine(path, profile):
    if not profile["fits"]:
        raise ValueError(f"need an estimated {profile['estimated_mib']} MiB, "
                         f"have {profile['usable_mib']} MiB after reserve and cap")
    cpu.verify(local_path(path), cpu.TARGETS[profile["target"]])
    return cpu.Engine(path, profile)


def request_task(args):
    request = tool.parse((args.root / "request.json").read_text(encoding="utf-8-sig"))
    return sources.read_request(args.provider, request)


def mapping(args):
    task, text = request_task(args)
    definition = task["tool"]
    report = {"provider": args.provider, "tool": definition["name"],
              "fields": list(definition["input_schema"]["properties"]),
              "input_chars": len(text), "has_system": bool(task["system"]), "cases": None}
    if args.cases:
        tool.authorize(args.root, "replay")
        source, cases = tool.read_cases(args.root, task, set(), args.provider)
        report.update(source=source, cases=len(cases), groups=len({c[3] for c in cases.values()}))
    return report


def fit(args, authority):
    root = args.root
    tool.check(0 <= args.temperature <= 2, "temperature must be between 0 and 2")
    output = root / "local.json"
    if output.exists():
        raise ValueError("local.json exists, fit in a fresh workflow directory")
    task, text = request_task(args)
    if args.cite is not None:
        tool.check(args.cite, "select a field to cite")
        task["cite"] = args.cite
        tool.output_schema(task, text)
    examples = []
    if args.examples:
        tool.authorize(root, "embed")
        with (root / "examples.jsonl").open(encoding="utf-8-sig") as stream:
            for row in stream:
                examples.append(tool.parse(row))
                tool.check(len(examples) <= 8, "use at most eight examples")
        tool.check(examples, "expected at least one approved example")
        tool.validate_examples(examples, task)
    profile = settings(args)
    engine = open_engine(args.model, profile)
    count = len(engine.tokens(tool.prompt(task, examples), text))
    recipe = {
        "version": VERSION, "runtime": cpu.RUNTIME, "target": args.target, "provider": args.provider,
        "sha256": cpu.TARGETS[args.target].sha256,
        "model": Path(os.path.relpath(args.model, root)).as_posix(),
        "context": profile["context"], "threads": profile["threads"],
        "budget_mib": args.budget_mib, "contract": task, "examples": examples,
        "temperature": args.temperature,
        "authority_sha256": fingerprint(authority),
    }
    identity = fingerprint(recipe)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"recipe": recipe, "id": identity}, stream, indent=2)
        stream.write("\n")
    return {**profile, "status": "fitted", "recipe_id": identity, "examples": len(examples),
            "request_tokens": count, "reserved_output_tokens": cpu.OUTPUT_TOKENS,
            "load_ms": engine.load_ms, "peak_mib": cpu.peak_mib()}


def reopen(root, authority, load=True):
    doc = tool.parse((root / "local.json").read_text(encoding="utf-8-sig"))
    try:
        recipe = doc["recipe"]
        key = recipe["target"]
        if (doc["id"] != fingerprint(recipe) or recipe["version"] != VERSION
                or recipe["runtime"] != cpu.RUNTIME or recipe["sha256"] != cpu.TARGETS[key].sha256
                or recipe["authority_sha256"] != fingerprint(authority)):
            raise ValueError("recipe, authority or runtime changed, review and fit again")
        tool.validate_tool(recipe["contract"]["tool"])
        excluded = tool.validate_examples(recipe["examples"], recipe["contract"])
        if excluded:
            tool.authorize(root, "embed")
        if not load:
            return doc["id"], recipe, excluded, None
        profile = cpu.plan(key, *cpu.host(), recipe["budget_mib"], recipe["context"], recipe["threads"])
        model = local_path(Path(recipe["model"]))
        if model.is_absolute() or model.drive:
            raise ValueError("expected relative GGUF path")
        return doc["id"], recipe, excluded, open_engine(root / model, profile)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed local.json") from exc


def infer(engine, task, instruction, text, temperature, seed):
    tool.check(tool.is_text(text), "expected nonempty plain input")
    tokens = engine.tokens(instruction, text)
    raw, elapsed = engine.generate(tokens, tool.output_schema(task, text), temperature=temperature, seed=seed)
    try:
        fields = tool.parse(raw)
        tool.validate_fields(fields, task["tool"], text, task.get("cite"))
    except ValueError as exc:
        raise RuntimeError(f"invalid local output ({exc})") from exc
    return fields, elapsed


def workload(root, recipe, excluded):
    provider = recipe.get("provider", "anthropic")
    task = recipe["contract"]
    source, cases = tool.read_cases(root, task, excluded, provider)
    return source, cases, fingerprint([provider, source, task, cases])


def saved_trial(root):
    authority = tool.authorize(root, "replay")
    identity, recipe, excluded, _ = reopen(root, authority, load=False)
    _, cases, workload_id = workload(root, recipe, excluded)
    stored = tool.parse((root / "replay.json").read_text(encoding="utf-8-sig"))
    try:
        report = stored["report"]
        tool.check(report["format"] == "carryform.diff-trial/1"
                   and stored["digest"] == fingerprint(report) and report["recipe_id"] == identity
                   and report["workload_id"] == workload_id and report["target"] == recipe["target"],
                   "changed replay, recipe or workload")
        draws = report["observations"]
        tool.check(len(draws) == len(cases), "incomplete replay")
        for row, (uid, case) in zip(draws, cases.items()):
            tool.check(row["id"] == uid and row["group"] == case[3]
                       and type(row["failure"]) is bool and type(row["regression"]) is bool
                       and (not row["regression"] or row["failure"])
                       and type(row["elapsed_ms"]) is int and row["elapsed_ms"] >= 0,
                       "invalid replay observation")
        tool.check(type(report["peak_mib"]) in (float, int) and report["peak_mib"] > 0,
                   "missing memory measurement")
        return report
    except (TypeError, KeyError) as exc:
        raise ValueError("invalid replay file") from exc


def execute(args):
    for value in vars(args).values():
        if isinstance(value, Path):
            local_path(value)
    if args.action == "init":
        return tool.initialize(args.root, args.blank, args.workflow), 0
    if args.action == "optimize":
        inputs = []
        seen = set()
        for folder, cents in args.trial:
            tool.check(cents.isascii() and cents.isdigit() and len(cents) <= 16, "invalid trial cost")
            trial = saved_trial(local_path(Path(folder)))
            digest = fingerprint(trial)
            tool.check(digest not in seen, "duplicate replay, compare different trials")
            seen.add(digest)
            inputs.append((trial, int(cents)))
        result = trials.screen(inputs, args.max_failure, args.max_regression, args.max_ms, args.max_peak_mib)
        return result, int(result["preferred_trial"] is None)
    if args.action == "fetch":
        return cpu.fetch(args.target, args.model), 0
    if args.action == "plan":
        if args.target is None:
            host = cpu.host()
            profiles = [cpu.plan(key, *host, args.budget_mib, args.context, args.threads)
                        for key in cpu.TARGETS]
            return {"candidates": profiles}, 0 if any(p["fits"] for p in profiles) else 2
        profile = settings(args)
        return profile, 0 if profile["fits"] else 2

    root = args.root
    authority = tool.authorize(root, args.action)
    if args.action == "map":
        return mapping(args), 0
    if args.action == "fit":
        return fit(args, authority), 0
    if args.action == "replay" and args.save and (root / "replay.json").exists():
        raise ValueError("replay.json already exists, use a fresh trial")
    identity, recipe, excluded, engine = reopen(root, authority)
    task = recipe["contract"]
    instruction = tool.prompt(task, recipe["examples"])
    temperature = recipe.get("temperature", 0)
    meta = {"recipe_id": identity, "target": recipe["target"], "load_ms": engine.load_ms,
            "provider": recipe.get("provider", "anthropic"), "temperature": temperature,
            "context": recipe["context"], "threads": recipe["threads"], "examples": len(recipe["examples"])}
    if args.action == "run":
        text = sys.stdin.read() if str(args.input) == "-" else args.input.read_text(encoding="utf-8-sig")
        seed = secrets.randbits(31) if temperature else 42
        fields, elapsed = infer(engine, task, instruction, text, temperature, seed)
        return {**meta, "seed": seed, "generation_ms": elapsed, "peak_mib": cpu.peak_mib(),
                "proposal": {"name": task["tool"]["name"], "input": fields}}, 0

    source, cases, workload_id = workload(root, recipe, excluded)
    expected, before, after, timings = {}, {}, {}, {}
    elapsed_ms = {}
    for uid, (text, recorded, approved, _) in cases.items():
        try:
            start = perf_counter()
            seed = int(fingerprint(uid)[:7], 16) if temperature else 42
            after[uid], timings[uid] = infer(engine, task, instruction, text, temperature, seed)
            elapsed_ms[uid] = round(1000 * (perf_counter() - start))
        except (ValueError, RuntimeError) as exc:
            raise type(exc)(f"{uid}: {exc}, no complete comparison") from exc
        before[uid], expected[uid] = recorded, approved
    report = compare(expected, before, after)
    lost = {row["id"] for row in report["changes"] if row["change"] == "lost"}
    failed = lost | {row["id"] for row in report["changes"] if row["change"] == "missed"}
    observations = [{"id": uid, "group": row[3], "failure": uid in failed, "regression": uid in lost,
                     "elapsed_ms": elapsed_ms[uid]} for uid, row in cases.items()]
    result = {**meta, "format": "carryform.diff-trial/1", "source": source,
              "generation_ms": timings, "peak_mib": cpu.peak_mib(),
              "exact_cases": len(cases) - len(failed), **report, "workload_id": workload_id,
              "observations": observations, "empirical": trials.summarize(observations)}
    if args.save:
        tool.check(tool.authorize(root, "replay") == authority, "authority changed")
        with (root / "replay.json").open("x", encoding="utf-8") as stream:
            json.dump({"report": result, "digest": fingerprint(result)}, stream, indent=2)
            stream.write("\n")
    return result, int(bool(failed))


def display(action, result):
    if action == "map":
        print(f"{result['provider']} -> {result['tool']} ({', '.join(result['fields'])})")
        print("Fit stores instructions and the tool schema. Input text stays outside the recipe.")
        if result["cases"] is not None:
            print(f"{result['cases']} reviewed cases across {result['groups']} groups")
    elif action == "optimize":
        for trial in result["trials"]:
            cost = trial["cents_per_accepted"]
            price = f"{cost:.2f} cents/accepted" if cost is not None else "no unit cost"
            status = ", ".join(trial["excluded"]) or "within observed limits"
            print(f"Trial {trial['trial']}  {trial['target']}  {price}  {status}")
        best = result["preferred_trial"]
        print(f"Development choice: trial {best}. Verify on a fresh sample." if best else "HOLD - no feasible trial")
    elif action == "plan" and "candidates" in result:
        print("CPU estimates only. Select one target explicitly before fetching or fitting.")
        for candidate in result["candidates"]:
            verdict = "fits" if candidate["fits"] else "insufficient RAM"
            print(f"{candidate['target']:16} {candidate['context']:4} tokens  "
                  f"{candidate['estimated_mib']:5} / {candidate['usable_mib']} MiB  {verdict}")
    elif action in ("plan", "fit"):
        print(f"{result['target']}  CPU  {result['threads']} threads  {result['context']} tokens")
        print(f"{result['weights_mib']} MiB weights + {result['kv_mib']} MiB cache + "
              f"{result['runtime_allowance_mib']} MiB allowance = {result['estimated_mib']} MiB estimated")
        verdict = "within budget" if result["fits"] else "insufficient RAM"
        print(f"{result['usable_mib']} MiB usable after reserve and cap, {verdict}")
        if action == "fit":
            print(f"Verified GGUF and loaded model. Saved local.json with {result['examples']} examples.")
    elif action == "replay":
        stats = result["empirical"]
        print(f"{result['source']}  {result['before']}/{result['fields']} fields")
        print(f"{result['target']}  {result['after']}/{result['fields']} fields  "
              f"{result['exact_cases']}/{result['cases']} exact cases")
        print(f"{stats['groups']} groups  {stats['failure_groups']} with errors  "
              f"{stats['regression_groups']} with new losses")
        for change in result["changes"][:30]:
            print(f"  {change['change'].upper():6}  {change['id']} / {change['field']}")
        if len(result["changes"]) > 30:
            print("Showing 30 changes. Use --json for all.")
        print(f"Process peak {result['peak_mib']} MiB, load {result['load_ms']} ms, "
              f"generation {sum(result['generation_ms'].values())} ms total")
        print("HOLD - local errors remain" if result["exact_cases"] != result["cases"]
              else "All recorded cases matched approvals. Review before use.")
    elif action == "run":
        print(json.dumps(result["proposal"], indent=2))
    else:
        print(result["status"])


def local_main(argv):
    args = arguments(argv)
    try:
        result, code = execute(args)
    except (OSError, UnicodeError) as exc:
        message = "check local input files, permissions and UTF-8 encoding"
        if isinstance(exc, FileExistsError):
            message = "destination exists, use a fresh path"
        elif args.action == "fetch":
            message = "download failed, check connectivity and local disk space"
        elif isinstance(exc, FileNotFoundError) and exc.filename:
            known = {"request.json", "authority.json", "local.json", "cases.jsonl", "examples.jsonl", "replay.json"}
            if Path(exc.filename).name in known:
                message = f"missing {Path(exc.filename).name}"
        print(message, file=sys.stderr)
        return 2
    except (ValueError, RuntimeError) as exc:
        print(f"{args.action} failed: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, RuntimeError) else 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        display(args.action, result)
    return code
