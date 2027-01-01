"""Compile one hosted tool definition into a reusable offline local recipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
from time import perf_counter

import carryform_accelerated as accelerated
import carryform_cpu as cpu
from carryform_diff import VERSION, compare
import carryform_ingest as ingest
import carryform_report as reporter
import carryform_sources as sources
from carryform_starters import STARTERS
import carryform_tool as tool
import carryform_trials as trials


def arguments(argv):
    parser = argparse.ArgumentParser(prog="carryform-diff", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    purge = commands.add_parser("purge-kv", help="remove retained KV from a stopped installation")
    purge.add_argument("root",type=Path)
    purge.add_argument("--json",action="store_true")
    init = commands.add_parser("init", help="create an isolated fictional workflow")
    init.add_argument("root", type=Path)
    sample = init.add_mutually_exclusive_group()
    sample.add_argument("--blank", action="store_true", help="only create an empty authority record")
    sample.add_argument("--workflow", choices=["incident", *STARTERS], default="incident")

    imp = commands.add_parser("import", help="ingest saved Anthropic/OpenAI/LiteLLM/Helicone/Langfuse logs")
    imp.add_argument("source", type=Path, help="saved JSONL export or directory of request/response JSON files")
    imp.add_argument("root", type=Path, help="new workflow directory")
    imp.add_argument("--owner", required=True, help="authorized data owner")
    imp.add_argument("--retain-days", type=int, default=30, help="retention window in days (default 30)")
    imp.add_argument("--provider", choices=sources.PROVIDERS, help="override auto-detected provider")

    rev = commands.add_parser("review", help="interactively approve, edit or skip imported cases")
    rev.add_argument("root", type=Path, help="workflow directory")
    rev.add_argument("--provider", choices=sources.PROVIDERS, default="anthropic")
    rev.add_argument("--save-examples", action="store_true", help="save approved rows into examples.jsonl")

    proxy = commands.add_parser("proxy", help="run a localhost-only (127.0.0.1) shadow-capture proxy")
    proxy.add_argument("root", type=Path, help="directory for scrubbed captured.jsonl")
    proxy.add_argument("--upstream", default="https://api.anthropic.com", help="upstream provider base URL")
    proxy.add_argument("--port", type=int, default=8787)
    proxy.add_argument("--owner", default="local-operator")
    proxy.add_argument("--retain-days", type=int, default=30)
    for command in (imp, proxy):
        command.add_argument("--allow-embed", action="store_true",
                             help="authorize example storage in a new workflow")

    mapping = commands.add_parser("map", help="inspect the local mapping of a saved API request")
    mapping.add_argument("--cases", action="store_true", help="also validate paired records and approvals")

    plan = commands.add_parser("plan", help="estimate a local hardware fit before downloading")
    fetch = commands.add_parser("fetch", help="download and check one pinned GGUF (online)")
    fit = commands.add_parser("fit", help="pin a local profile, tool and optional examples")

    replay = commands.add_parser("replay", help="compare saved hosted responses with local calls")
    replay.add_argument("--audit", action="store_true", help="disable prompt reuse and speculative decoding")
    replay.add_argument("--save", action="store_true", help="save a private replay.json for comparison")
    replay.add_argument("--html", type=Path, help="write a standalone offline HTML readiness report")
    replay.add_argument("--md", type=Path, help="write a Markdown readiness report")
    replay.add_argument("--include-values", action="store_true", help="include input/answer excerpts in HTML/MD report")
    replay.add_argument("--monthly-calls", type=int, help="optional monthly call volume for cost worksheet")
    replay.add_argument("--api-cost-per-1k", type=float, help="optional hosted API cost per 1,000 calls (USD)")
    replay.add_argument("--local-monthly-cost", type=float, help="optional allocated local hardware/ops cost per month (USD)")

    optimize = commands.add_parser("optimize", help="screen matched development trials against hard limits")
    optimize.add_argument("--trial", nargs=2, action="append", required=True, metavar=("ROOT", "COST_CENTS"))
    for option in ("max-failure", "max-regression", "max-ms", "max-peak-mib"):
        optimize.add_argument("--" + option, type=float, required=option in ("max-ms", "max-peak-mib"))
    optimize.add_argument("--tier", choices=("custom", "screening", "certification"), default="custom")
    optimize.add_argument("--confidence", type=float, help="simultaneous confidence for custom comparison")
    optimize.add_argument("--html", type=Path, help="write a standalone offline HTML trial report")
    optimize.add_argument("--md", type=Path, help="write a Markdown trial report")

    run = commands.add_parser("run", help="propose one local tool call from new text")
    handoff = commands.add_parser("handoff", help="verify the installation and write a portable metadata receipt")

    bundle = commands.add_parser("export-bundle", help="package workflow files into a carryform.diff-bundle/1 archive")
    bundle.add_argument("root", type=Path, help="workflow directory")
    bundle.add_argument("-o", "--output", type=Path, required=True, help="output .tar.gz path")
    bundle.add_argument("--sign-key", type=Path, help="optional Ed25519 private key (PEM or 32-byte seed)")
    bundle.add_argument("--generate-key", type=Path, help="generate a new Ed25519 key pair at this path and sign with it")

    bench = commands.add_parser("bench", help="measure comparator speed and memory locally")
    bench.add_argument("--cases", type=int, default=5000, help="synthetic cases to benchmark (default 5000)")
    bench.add_argument("--fields", type=int, default=8, help="fields per case (default 8)")

    for cmd in (mapping, fit, replay, run, handoff):
        cmd.add_argument("root", type=Path, help="workflow directory")
    for cmd in (mapping, fit):
        cmd.add_argument("--provider", choices=sources.PROVIDERS, default="anthropic")

    plan.add_argument("target", nargs="?", choices=cpu.TARGETS,
                      help="omit to check every catalog model against the same RAM snapshot")
    fetch.add_argument("target", choices=cpu.TARGETS)
    fetch.add_argument("model", type=Path, help="local GGUF path")
    fit.add_argument("target", choices=[*cpu.TARGETS,*accelerated.BACKENDS])
    fit.add_argument("model", type=Path, nargs="?", help="local GGUF file or the selected accelerator manifest")

    for cmd in (plan, fit):
        cmd.add_argument("--budget-mib", type=int, help="cap the estimated process memory")
        cmd.add_argument("--context", type=int)
        cmd.add_argument("--threads", type=int)
        cmd.add_argument("--kv-type", choices=cpu.KV_TYPES, default=None if cmd is fit else "q8",
                         help="KV cache precision: q8 (50%% less KV RAM, default), q4, or f16")
        cmd.add_argument("--max-output-tokens", type=int, default=cpu.OUTPUT_TOKENS,
                         help=f"reserved output tokens per call (default {cpu.OUTPUT_TOKENS})")
    for cmd in (plan, fit, replay, run):
        cmd.add_argument("--device", choices=cpu.DEVICES, default="auto",
                         help="execution device: auto, cpu, metal, or cuda")
        cmd.add_argument("--gpu-layers", type=int, help="GPU layers to offload (-1 for all, 0 for CPU)")

    fit.add_argument("--backend", choices=cpu.BACKENDS, default="llama-cpp",
                     help="select a pinned llama-cpp, mlx or vllm release, or an unpinned loopback endpoint")
    fit.add_argument("--kv-cache-mib",type=int,default=0,
                     help="explicitly retain local KV data under this workflow until its retention date")
    fit.add_argument("--endpoint", help="loopback URL for --backend openai-compat (e.g. http://127.0.0.1:11434)")
    fit.add_argument("--model-name", help="model identifier on the loopback openai-compat server")
    fit.add_argument("--examples", action="store_true", help="embed approved examples.jsonl in local.json")
    fit.add_argument("--example-format", choices=("auto", "system", "chat"), default="auto",
                     help="how to place few-shot examples (auto uses chat turns for Granite/Llama/ChatML)")
    fit.add_argument("--temperature", type=float, default=0, help="0 for greedy or up to 2 for sampling")
    fit.add_argument("--cite", metavar="FIELD", help="require one evidence line unless FIELD is unknown")
    run.add_argument("input", type=Path, help="UTF-8 text file, or - for stdin")

    for cmd in (init, imp, rev, mapping, plan, fetch, fit, replay, optimize, run, handoff, bundle, bench):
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
    return cpu.plan(
        args.target,
        *cpu.host(),
        args.budget_mib,
        args.context,
        args.threads,
        device=getattr(args, "device", "auto"),
        gpu_layers=getattr(args, "gpu_layers", None),
        kv_type=getattr(args, "kv_type", "f16"),
        max_output_tokens=getattr(args, "max_output_tokens", cpu.OUTPUT_TOKENS),
    )


def open_engine(path, profile, *, backend="llama-cpp", endpoint=None, model_name=None, device_requested="auto"):
    if backend not in cpu.BACKENDS:
        raise ValueError("unknown runtime backend")
    if backend in accelerated.BACKENDS:
        return accelerated.engine(path, profile)
    if backend == "openai-compat":
        return cpu.OpenAICompatEngine(endpoint, model_name, profile)
    if not profile["fits"]:
        if profile.get("status") == "insufficient_vram":
            raise ValueError("insufficient free video memory for the selected layers and cache")
        if not profile.get("verified_hash", True):
            raise ValueError(f"{profile['target']} has no verified SHA-256 hash; use a verified target or --backend openai-compat")
        raise ValueError(f"need an estimated {profile['estimated_mib']} MiB, "
                         f"have {profile['usable_mib']} MiB after reserve and cap")
    cpu.verify(local_path(path), cpu.TARGETS[profile["target"]])
    return cpu.Engine(path, {**profile, "device_requested": device_requested})


def request_task(args):
    request = tool.parse((args.root / "request.json").read_text(encoding="utf-8-sig"))
    return sources.read_request_turns(args.provider, request)


def mapping(args):
    task, text, turns = request_task(args)
    tools = tool.contract_tools(task)
    report = {
        "provider": args.provider,
        "tool": tools[0]["name"] if len(tools) == 1 else [t["name"] for t in tools],
        "tools_count": len(tools),
        "fields": list(tools[0]["input_schema"]["properties"]) if len(tools) == 1 else ["tool", "arguments"],
        "input_chars": len(text),
        "turns": len(turns),
        "has_system": bool(task["system"]),
        "cases": None,
    }
    if args.cases:
        tool.authorize(args.root, "replay")
        source, cases = tool.read_cases(args.root, task, set(), args.provider)
        report.update(source=source, cases=len(cases), groups=len({c[3] for c in cases.values()}))
    return report


def _resolve_example_format(requested, target_key):
    if requested != "auto":
        return requested
    if target_key in accelerated.BACKENDS:
        return "chat"
    template = cpu.TARGETS[target_key].template
    return "chat" if template in ("granite", "chatml", "llama3", "gemma", "mistral") else "system"


def _prompt_and_examples(task, examples, example_format):
    if example_format == "chat" and examples:
        return tool.prompt(task, []), examples
    return tool.prompt(task, examples), None


def fit(args, authority):
    root = args.root
    tool.check(0 <= args.temperature <= 2, "temperature must be between 0 and 2")
    output = root / "local.json"
    if output.exists():
        raise ValueError("local.json exists, fit in a fresh workflow directory")
    task, text, turns = request_task(args)
    if args.cite is not None:
        tool.check(args.cite, "select a field to cite")
        task["cite"] = args.cite
        tool.output_schema(task, text)
    examples = []
    if args.examples:
        tool.authorize(root, "embed")
        with (root / "examples.jsonl").open(encoding="utf-8-sig") as stream:
            for row in stream:
                if not row.strip():
                    continue
                examples.append(tool.parse(row))
                tool.check(len(examples) <= 8, "use at most eight examples")
        tool.check(examples, "expected at least one approved example")
        tool.validate_examples(examples, task)

    example_format = _resolve_example_format(args.example_format, args.target)
    instruction, chat_examples = _prompt_and_examples(task, examples, example_format)
    backend = args.backend
    if backend in accelerated.BACKENDS:
        tool.check(args.kv_type is None, "select the KV format in the accelerator manifest")
    elif args.kv_type is None:
        args.kv_type = "q8"
    quota = getattr(args, "kv_cache_mib", 0)
    if quota:
        tool.check(1 <= quota <= 16384 and backend in ("llama-cpp","mlx"),
                   "disk KV requires a managed cache backend and a 1–16384 MiB quota")
    tool.check((backend in accelerated.BACKENDS and args.target == backend) or
               (backend not in accelerated.BACKENDS and args.target in cpu.TARGETS), "target and backend disagree")
    if backend == "openai-compat":
        tool.check(bool(args.endpoint) and bool(args.model_name),
                   "openai-compat backend requires --endpoint and --model-name")
        profile = {
            "target": args.target,
            "context": args.context or 2048,
            "threads": args.threads or 4,
            "kv_type": args.kv_type,
            "device": "local-server",
            "gpu_layers": 0,
            "max_output_tokens": args.max_output_tokens,
            "weights_mib": 0,
            "kv_mib": 0,
            "runtime_allowance_mib": 0,
            "estimated_mib": 0,
            "usable_mib": 0,
            "fits": True,
        }
        engine = open_engine(None, profile, backend=backend, endpoint=args.endpoint, model_name=args.model_name)
        messages = engine.tokens(instruction, text, history=turns if len(turns) > 1 else None, examples=chat_examples)
        count = engine.prompt_budget(messages)
        peak = cpu.peak_mib(engine)
        profile["request_tokens_estimated"] = True
        recipe = {
            "version": VERSION, "runtime": engine.runtime_version, "backend": backend,
            "endpoint": engine.endpoint, "model_name": engine.model_name, "unpinned_weights": True,
            "target": args.target, "provider": args.provider, "sha256": "",
            "context": profile["context"], "threads": profile["threads"],
            "device": "local-server", "gpu_layers": 0, "kv_type": args.kv_type,
            "max_output_tokens": args.max_output_tokens, "example_format": example_format,
            "budget_mib": args.budget_mib, "contract": task, "examples": examples,
            "temperature": args.temperature, "authority_sha256": fingerprint(authority),
        }
    else:
        tool.check(args.model is not None, "provide a local GGUF or native engine manifest")
        if backend in accelerated.BACKENDS:
            profile = accelerated.profile(args.model,backend)
            tool.check(args.device in ("auto",profile["device"]) and args.context in (None,profile["context"])
                       and args.threads in (None,1) and args.gpu_layers in (None,-1) and not args.budget_mib,
                       "hardware settings must match the accelerator manifest")
            profile["max_output_tokens"] = args.max_output_tokens
        else:
            profile = settings(args)
        engine = open_engine(args.model, profile, backend=backend, device_requested=args.device)
        try:
            count = len(engine.tokens(
                instruction, text,
                reserve=args.max_output_tokens,
                history=turns if len(turns) > 1 else None,
                examples=chat_examples,
            ))
            peak = cpu.peak_mib(engine)
        finally:
            engine.close()
        runtime_ver = getattr(engine, "runtime_version", cpu.RUNTIME)
        if not isinstance(runtime_ver, str):
            runtime_ver = cpu.RUNTIME
        device_val = getattr(engine, "device", profile["device"])
        if not isinstance(device_val, str):
            device_val = profile["device"]
        gpu_layers_val = getattr(engine, "gpu_layers", profile["gpu_layers"])
        if type(gpu_layers_val) is not int:
            gpu_layers_val = profile["gpu_layers"]
        recipe = {
            "version": VERSION, "runtime": runtime_ver, "backend": backend,
            "target": args.target, "provider": args.provider,
            "sha256": profile["sha256"] if backend in accelerated.BACKENDS else cpu.TARGETS[args.target].sha256,
            "model": Path(os.path.relpath(args.model, root)).as_posix(),
            "context": profile["context"], "threads": profile["threads"],
            "device": device_val, "gpu_layers": gpu_layers_val,
            "kv_type": profile["kv_type"], "max_output_tokens": args.max_output_tokens,
            "example_format": example_format,
            "budget_mib": args.budget_mib, "contract": task, "examples": examples,
            "temperature": args.temperature, "authority_sha256": fingerprint(authority),
        }
    if quota:
        recipe["kv_cache_mib"] = quota
    identity = fingerprint(recipe)
    with output.open("x", encoding="utf-8") as stream:
        json.dump({"recipe": recipe, "id": identity}, stream, indent=2)
        stream.write("\n")
    return {
        **profile, "device": recipe["device"], "gpu_layers": recipe["gpu_layers"],
        "status": "fitted", "recipe_id": identity, "examples": len(examples),
        "example_format": example_format, "backend": backend,
        "unpinned_weights": backend == "openai-compat",
        "request_tokens": count, "reserved_output_tokens": args.max_output_tokens,
        "load_ms": engine.load_ms, "peak_mib": peak,
    }


def reopen(root, authority, load=True, *, device_override=None, gpu_layers_override=None, audit=False):
    doc = tool.parse((root / "local.json").read_text(encoding="utf-8-sig"))
    try:
        recipe = doc["recipe"]
        key = recipe["target"]
        backend = recipe.get("backend", "llama-cpp")
        native = backend in accelerated.BACKENDS
        runtime_ok = (native or (backend == "openai-compat" and recipe["runtime"] == "openai-compat" and recipe.get("unpinned_weights") is True)
                      or (backend == "llama-cpp" and cpu.runtime_compatible(recipe["runtime"])))
        sha_ok = native or backend == "openai-compat" or recipe["sha256"] == cpu.TARGETS[key].sha256
        if (doc["id"] != fingerprint(recipe) or recipe["version"] != VERSION
                or not runtime_ok or not sha_ok
                or recipe["authority_sha256"] != fingerprint(authority)):
            raise ValueError("recipe, authority or runtime changed, review and fit again")
        tool.validate_tools(tool.contract_tools(recipe["contract"]))
        excluded = tool.validate_examples(recipe["examples"], recipe["contract"])
        if excluded:
            tool.authorize(root, "embed")
        if native:
            model = local_path(Path(recipe["model"]))
            tool.check(not model.is_absolute() and not model.drive and gpu_layers_override is None
                       and device_override in (None,recipe["device"]), "cannot override a native release")
            spec = accelerated.profile(root/model,backend,verify=False)
            tool.check(all(recipe[k]==spec[k] for k in ("target","runtime","sha256","device","context","kv_type")),
                       "native release changed")
            if load:
                spec.update(deterministic_audit=audit,max_output_tokens=recipe["max_output_tokens"])
                if not audit and recipe.get("kv_cache_mib"):
                    spec["slot_store"] = dict(root=root,until=authority["retain_until"],mib=recipe["kv_cache_mib"])
                return doc["id"],recipe,excluded,accelerated.engine(root/model,spec)
        if not load:
            return doc["id"], recipe, excluded, None
        if backend == "openai-compat":
            return doc["id"], recipe, excluded, open_engine(
                None, recipe, backend=backend, endpoint=recipe["endpoint"], model_name=recipe["model_name"]
            )
        device = device_override if device_override is not None else recipe.get("device", "auto")
        # Earlier auto fits could record a detected GPU despite running with zero layers.
        # Explicit GPU fits already reject zero layers. Keep explicit overrides strict.
        if device_override is None and recipe.get("gpu_layers") == 0 and device in ("cuda", "metal"):
            device = "cpu"
        gpu_layers = gpu_layers_override if gpu_layers_override is not None else recipe.get("gpu_layers")
        profile = cpu.plan(
            key, *cpu.host(), recipe["budget_mib"], recipe["context"], recipe["threads"],
            device=device, gpu_layers=gpu_layers,
            kv_type=recipe.get("kv_type", "f16"),
            max_output_tokens=recipe.get("max_output_tokens", cpu.OUTPUT_TOKENS),
        )
        if not audit and recipe.get("kv_cache_mib"):
            profile["slot_store"] = dict(root=root, until=authority["retain_until"], mib=recipe["kv_cache_mib"])
        model = local_path(Path(recipe["model"]))
        if model.is_absolute() or model.drive:
            raise ValueError("expected relative GGUF path")
        return doc["id"], recipe, excluded, open_engine(
            root / model, profile, device_requested=device
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed local.json") from exc


def infer(engine, task, instruction, text, temperature, seed, *, history=None, examples=None, max_tokens=None,
          on_token=None, cancelled=None, deterministic_audit=False):
    tool.check(tool.is_text(text), "expected nonempty plain input")
    tok_kwargs = {}
    if history is not None:
        tok_kwargs["history"] = history
    if examples is not None:
        tok_kwargs["examples"] = examples
    tokens = engine.tokens(instruction, text, **tok_kwargs)
    gen_kwargs = {"temperature": temperature, "seed": seed}
    if isinstance(engine, accelerated.LocalAccelerator):
        gen_kwargs["speculative_mode"] = engine.speculative_mode
    if deterministic_audit:
        gen_kwargs["deterministic_audit"] = True
    if on_token is not None or cancelled is not None:
        gen_kwargs.update(on_token=on_token, cancelled=cancelled)
    if max_tokens is not None and max_tokens != cpu.OUTPUT_TOKENS:
        gen_kwargs["max_tokens"] = max_tokens
    raw, elapsed = engine.generate(tokens, tool.output_schema(task, text), **gen_kwargs)
    try:
        fields = tool.parse(raw)
        target = task if tool.is_multi_tool(task) else task["tool"]
        tool.validate_fields(fields, target, text, task.get("cite"))
    except ValueError as exc:
        raise RuntimeError(f"invalid local output ({exc})") from exc
    return fields, elapsed


def workload(root, recipe, excluded):
    provider = recipe.get("provider", "anthropic")
    task = recipe["contract"]
    source, cases = tool.read_cases(root, task, excluded, provider)
    # Strip optional turns tuple from fingerprint input so single-turn workload IDs match v0.2 exactly
    norm = {uid: row[:4] for uid, row in cases.items()}
    return source, cases, fingerprint([provider, source, task, norm])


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


def manifest(root, verify=True):
    """A reference to the fitted recipe. No material or access grant is exported."""
    authority = tool.authorize(root, "run")
    identity, recipe, _, _ = reopen(root, authority, load=False)
    if verify and recipe.get("backend") in accelerated.BACKENDS:
        accelerated.profile(root / recipe["model"],recipe["backend"])
    if recipe.get("backend", "llama-cpp") == "llama-cpp":
        path = local_path(Path(recipe["model"]))
        tool.check(not path.drive and not path.is_absolute(), "expected a relative GGUF path")
        if verify:
            cpu.verify(root / path, cpu.TARGETS[recipe["target"]])
    return {
        "format": "carryform.handoff/1", "recipe_id": identity,
        "target": recipe["target"], "sha256": recipe["sha256"],
        "runtime": recipe["runtime"], "context": recipe["context"], "threads": recipe["threads"],
        "retain_until": authority["retain_until"], "production_approved": False,
    }


def _run_bench(cases_count, fields_count):
    import tracemalloc
    approved = {f"c-{i:06d}": {f"f{j}": f"val_{(i + j) % 7}" if j % 2 else (i % 2 == 0) for j in range(fields_count)}
                for i in range(cases_count)}
    before = {k: dict(v) for k, v in approved.items()}
    after = {k: dict(v) for k, v in approved.items()}
    for i in range(0, cases_count, 50):
        after[f"c-{i:06d}"]["f0"] = not after[f"c-{i:06d}"]["f0"]
    tracemalloc.start()
    t0 = perf_counter()
    res = compare(approved, before, after)
    elapsed_ms = round((perf_counter() - t0) * 1000, 2)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_fields = cases_count * fields_count
    rate = round(total_fields / max(elapsed_ms / 1000.0, 1e-6))
    return {
        "cases": cases_count,
        "fields_per_case": fields_count,
        "total_fields": total_fields,
        "elapsed_ms": elapsed_ms,
        "fields_per_sec": rate,
        "traced_peak_mib": round(peak / cpu.MIB, 2),
        "lost": res["counts"]["lost"],
    }


def execute(args):
    for value in vars(args).values():
        if isinstance(value, Path):
            local_path(value)
    if args.action == "purge-kv":
        from carryform_slots import purge
        return {"removed": purge(local_path(args.root))}, 0
    if args.action == "init":
        return tool.initialize(args.root, args.blank, args.workflow), 0
    if args.action == "bench":
        return _run_bench(args.cases, args.fields), 0
    if args.action == "import":
        return ingest.import_logs(
            args.source, args.root,
            owner=args.owner, retain_days=args.retain_days, provider_override=args.provider, allow_embed=args.allow_embed,
        ), 0
    if args.action == "review":
        return ingest.review_cases(args.root, save_examples=args.save_examples, provider=args.provider,
                                   output_stream=sys.stderr if args.json else sys.stdout), 0
    if args.action == "proxy":
        server = ingest.start_shadow_proxy(
            args.root, args.upstream, port=args.port, owner=args.owner, retain_days=args.retain_days,
            allow_embed=args.allow_embed,
        )
        print(f"Carryform Local shadow proxy listening on http://127.0.0.1:{args.port} -> {args.upstream}", flush=True)
        print(f"Scrubbed logs written to {args.root / 'captured.jsonl'}. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return {"status": "stopped"}, 0
    if args.action == "export-bundle":
        key_path = args.sign_key
        if args.generate_key:
            ingest.generate_signing_key(args.generate_key)
            key_path = args.generate_key
        return ingest.export_bundle(args.root, args.output, sign_key=key_path), 0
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
        result = trials.screen(inputs, args.max_failure, args.max_regression, args.max_ms, args.max_peak_mib,
                               tier=args.tier, confidence=args.confidence)
        if args.html or args.md:
            reporter.write_reports("optimize", result, html_path=args.html, md_path=args.md)
        return result, int(result["preferred_trial"] is None)
    if args.action == "fetch":
        return cpu.fetch(args.target, args.model), 0
    if args.action == "plan":
        if args.target is None:
            host_info = cpu.host()
            profiles = [
                cpu.plan(
                    key, *host_info, args.budget_mib, args.context, args.threads,
                    device=args.device, gpu_layers=args.gpu_layers,
                    kv_type=args.kv_type, max_output_tokens=args.max_output_tokens,
                )
                for key in cpu.TARGETS
            ]
            return {"candidates": profiles}, 0 if any(p["fits"] for p in profiles) else 2
        profile = settings(args)
        return profile, 0 if profile["fits"] else 2

    root = args.root
    if args.action == "handoff":
        record = manifest(root)
        with (root / "handoff.json").open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        return record, 0
    authority = tool.authorize(root, args.action)
    if args.action == "map":
        return mapping(args), 0
    if args.action == "fit":
        return fit(args, authority), 0
    if args.action == "replay" and args.save and (root / "replay.json").exists():
        raise ValueError("replay.json already exists, use a fresh trial")
    device_override = args.device if getattr(args, "device", "auto") != "auto" else None
    gpu_override = getattr(args, "gpu_layers", None)
    identity, recipe, excluded, engine = reopen(
        root, authority, device_override=device_override, gpu_layers_override=gpu_override, audit=getattr(args,"audit",False)
    )
    try:
        audit = getattr(args, "audit", False)
        if audit and recipe.get("unpinned_weights"):
            raise ValueError("audit requires a pinned backend")
        return _evaluate(args, root, authority, identity, recipe, excluded, engine, audit)
    finally:
        engine.close()


def _evaluate(args, root, authority, identity, recipe, excluded, engine, audit):
    task = recipe["contract"]
    ex_format = recipe.get("example_format", "system")
    instruction, chat_examples = _prompt_and_examples(task, recipe["examples"], ex_format)
    if not audit:
        engine.prime(instruction, examples=chat_examples)
    temperature = recipe.get("temperature", 0)
    max_output = recipe.get("max_output_tokens", cpu.OUTPUT_TOKENS)
    meta = {
        "recipe_id": identity, "target": recipe["target"], "load_ms": engine.load_ms,
        "deterministic_audit": audit, "runtime": recipe["runtime"],
        "weight_sha256": recipe.get("sha256") or None,
        "provider": recipe.get("provider", "anthropic"), "temperature": temperature,
        "context": recipe["context"], "threads": recipe["threads"], "examples": len(recipe["examples"]),
        "device": recipe.get("device", "cpu"), "kv_type": recipe.get("kv_type", "f16"),
    }
    if recipe.get("unpinned_weights"):
        meta["unpinned_weights"] = True
    if args.action == "run":
        text = sys.stdin.read() if str(args.input) == "-" else args.input.read_text(encoding="utf-8-sig")
        seed = secrets.randbits(31) if temperature else 42
        fields, elapsed = infer(
            engine, task, instruction, text, temperature, seed,
            examples=chat_examples, max_tokens=max_output,
        )
        proposal = fields if tool.is_multi_tool(task) else {"name": task["tool"]["name"], "input": fields}
        return {**meta, "seed": seed, "generation_ms": elapsed, "peak_mib": cpu.peak_mib(engine),
                "proposal": proposal}, 0

    source, cases, workload_id = workload(root, recipe, excluded)
    expected, before, after, timings = {}, {}, {}, {}
    observations = []
    details = {}
    for uid, row in cases.items():
        text, recorded, approved, _group = row[:4]
        turns = row[4] if len(row) > 4 else None
        try:
            start = perf_counter()
            seed = int(fingerprint(uid)[:7], 16) if temperature else 42
            after[uid], timings[uid] = infer(
                engine, task, instruction, text, temperature, seed,
                history=turns, examples=chat_examples, max_tokens=max_output, deterministic_audit=audit,
            )
            if audit and isinstance(engine,accelerated.VllmBackend) and temperature==0:
                meta.setdefault("recompute_canaries",{}).update(engine.receipt)
            tokens = getattr(engine, "completion_tokens", None)
            observations.append({"id": uid, "group": _group, "status": "valid", "seed": seed,
                                 "tokens": tokens if type(tokens) is int and tokens >= 0 else None,
                                 "elapsed_ms": round(1000 * (perf_counter() - start))})
        except (ValueError, RuntimeError) as exc:
            raise type(exc)(f"{uid}: {exc}, no complete comparison") from exc
        before[uid], expected[uid] = recorded, approved
        if getattr(args, "include_values", False):
            details[uid] = {"text": text, "approved": approved, "before": recorded, "after": after[uid]}
    report = compare(expected, before, after)
    lost = {row["id"] for row in report["changes"] if row["change"] == "lost"}
    failed = lost | {row["id"] for row in report["changes"] if row["change"] == "missed"}
    for obs in observations:
        obs.update(failure=obs["id"] in failed, regression=obs["id"] in lost)
    result = {**meta, "format": "carryform.diff-trial/1", "source": source,
              "generation_ms": timings, "peak_mib": cpu.peak_mib(engine),
              "exact_cases": len(cases) - len(failed), **report, "workload_id": workload_id,
              "observations": observations, "empirical": trials.summarize(observations)}
    if args.save:
        tool.check(tool.authorize(root, "replay") == authority, "authority changed")
        with (root / "replay.json").open("x", encoding="utf-8") as stream:
            json.dump({"report": result, "digest": fingerprint(result)}, stream, indent=2)
            stream.write("\n")
    if args.html or args.md:
        cost_params = None
        if args.monthly_calls is not None or args.api_cost_per_1k is not None or args.local_monthly_cost is not None:
            cost_params = {
                "monthly_calls": args.monthly_calls,
                "api_cost_per_1k_usd": args.api_cost_per_1k,
                "local_monthly_usd": args.local_monthly_cost,
            }
        reporter.write_reports(
            "replay", result,
            html_path=args.html, md_path=args.md,
            details=details if args.include_values else None,
            cost_params=cost_params,
        )
    return result, int(bool(failed))


def plan_verdict(plan, success):
    if plan.get("status") == "unverified_hash" or not plan.get("verified_hash", True):
        return "unverified hash (use openai-compat or pin SHA-256)"
    if plan.get("status") == "insufficient_vram":
        return "insufficient VRAM"
    return success if plan["fits"] else "insufficient RAM"


def display(action, result, root=None):
    if action == "purge-kv":
        print(f"Removed {result['removed']} KV files.")
        return
    if action == "handoff":
        print(f"Verified {result['target']} and recipe {result['recipe_id'][:12]}.")
        print("Saved handoff.json. Open this directory in Carryform Work for local execution.")
        print("Development only. No data uploaded or production access granted.")
    elif action == "export-bundle":
        sig = f"signed (Ed25519 key {result['public_key_sha256'][:12]})" if result["signed"] else "unsigned"
        print(f"Exported {result['bundle']} ({len(result['files'])} files, {sig}, weights excluded).")
        print(result["signature_notice"])
    elif action == "import":
        print(f"Imported {result['approved_cases']} approved and {result['pending_review']} pending cases ({result['provider']}).")
        print(f"Authority recorded until {result['retain_until']}. Next step: carryform-diff {result['next']} {result['workflow_dir']}")
    elif action == "review":
        print(f"Reviewed cases: {result['approved']} approved, {result['examples_saved']} examples, "
              f"{result['skipped']} skipped, {result['remaining']} remaining.")
    elif action == "bench":
        print(f"Compared {result['cases']} cases ({result['total_fields']:,} fields) in "
              f"{result['elapsed_ms']} ms ({result['fields_per_sec']:,} fields/sec, "
              f"{result['traced_peak_mib']} MiB peak Python heap).")
    elif action == "map":
        tool_label = result["tool"] if isinstance(result["tool"], str) else ", ".join(result["tool"])
        print(f"{result['provider']} -> {tool_label} ({', '.join(result['fields'])})")
        print("Fit stores instructions and the tool schema. Input text stays outside the recipe.")
        if result["cases"] is not None:
            print(f"{result['cases']} reviewed cases across {result['groups']} groups")
    elif action == "optimize":
        for trial in result["trials"]:
            cost = trial["cents_per_accepted"]
            price = f"{cost:.2f} cents/accepted" if cost is not None else "no unit cost"
            status = ", ".join(trial["excluded"]) or "within observed limits"
            print(trials.bounds_text(result, trial))
            print(f"Trial {trial['trial']}  {trial['target']}  {price}  {status}")
        best = result["preferred_trial"]
        print(f"Development choice: trial {best}. Verify on a fresh sample." if best else "HOLD - no feasible trial")
    elif action == "plan" and "candidates" in result:
        print("Local fit estimates only. Select one verified target explicitly before fetching or fitting.")
        for candidate in result["candidates"]:
            verdict = plan_verdict(candidate, "fits")
            print(f"{candidate['target']:16} {candidate['origin']:2} {candidate['device']:5} "
                  f"{candidate['context']:4} tok ({candidate['kv_type']:3})  "
                  f"{candidate['estimated_mib']:5} / {candidate['usable_mib']} MiB  {verdict}")
    elif action in ("plan", "fit"):
        print(f"{result['target']}  {result['device'].upper()}  {result['threads']} threads  "
              f"{result['context']} tokens  kv={result.get('kv_type', 'f16')}")
        if result.get("backend") in accelerated.BACKENDS:
            print(f"{result['weights_mib']} MiB snapshot. Verified {result['runtime']}.")
            print(f"Saved local.json with {result['examples']} examples.")
            return
        print(f"{result['weights_mib']} MiB weights + {result['kv_mib']} MiB cache + "
              f"{result['runtime_allowance_mib']} MiB allowance = {result['estimated_mib']} MiB estimated")
        verdict = plan_verdict(result, "within budget")
        print(f"{result['usable_mib']} MiB usable after reserve and cap, {verdict}")
        if action == "fit":
            if result.get("unpinned_weights"):
                print("WARNING: openai-compat server cannot be SHA-256 weight-pinned like a local GGUF.")
            print(f"Saved local.json with {result['examples']} examples ({result.get('example_format', 'system')} format).")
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
        if result["exact_cases"] != result["cases"]:
            print("HOLD - local errors remain")
            if root is not None:
                print(f"Next step: run 'carryform-diff export-bundle {root} -o bundle.tar.gz' to fit a local adapter in Carryform without losing verified cases.")
        else:
            print("All recorded cases matched approvals. Review before use.")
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
            known = {"request.json", "authority.json", "local.json", "cases.jsonl", "examples.jsonl", "replay.json", "pending.jsonl"}
            if Path(exc.filename).name in known:
                message = f"missing {Path(exc.filename).name}"
        print(message, file=sys.stderr)
        return 2
    except (ValueError, RuntimeError) as exc:
        print(f"{args.action} failed: {exc}", file=sys.stderr)
        return 3 if isinstance(exc, RuntimeError) else 2
    if getattr(args, "json", False):
        print(json.dumps(result, indent=2))
    else:
        display(args.action, result, getattr(args, "root", None))
    return code
