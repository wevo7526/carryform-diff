import json
from pathlib import Path
import time

import carryform_cpu as cpu
import carryform_local as local
import carryform_tool as tool
from .output import header, say


class Recipe:
    """One fitted GGUF owned by this process. Revalidate authority on each turn."""
    def __init__(self, root):
        self.root = local.local_path(Path(root))
        self.engine = None
        self.identity = None
        self.options = {}
        self.check()

    def check(self):
        identity, spec, _, _ = local.reopen(self.root, tool.authorize(self.root, "run"), load=False)
        if spec.get("backend", "llama-cpp") != "llama-cpp":
            raise ValueError("Open a fitted GGUF recipe for direct offline execution.")
        if self.identity and identity != self.identity:
            self.close()
            raise ValueError("Recipe changed. Reopen the directory.")
        self.identity, self.spec = identity, spec

    def profile(self, overrides=None):
        s = self.spec
        options = dict(context=s["context"], threads=s["threads"], budget=s.get("budget_mib"),
                       kv_type=s.get("kv_type", "f16"), max_output_tokens=s.get("max_output_tokens", cpu.OUTPUT_TOKENS),
                       device=s.get("device","cpu"), gpu_layers=s.get("gpu_layers"))
        if options["gpu_layers"] == 0:
            options["device"] = "cpu"
        options.update(self.options if overrides is None else overrides)
        if options["device"] == "auto":
            raise ValueError("Select a device with /set device cpu, cuda or metal.")
        return cpu.plan(s["target"], *cpu.host(), **options)

    def change(self, key, value):
        if key not in ("threads", "device", "gpu_layers", "kv_type", "budget"):
            raise ValueError("Choose threads, device, gpu_layers, kv_type or budget (MiB).")
        if key == "device" and value not in ("cpu", "cuda", "metal"):
            raise ValueError("Select cpu, cuda or metal.")
        updated = {**self.options, key:value if key in ("device","kv_type") else int(value)}
        if key == "device":
            updated["gpu_layers"] = 0 if value == "cpu" else -1
        plan = self.profile(updated)
        if key=="gpu_layers" and plan["device"] == "cpu" and updated[key]:
            raise ValueError("Select an available accelerator first.")
        if not plan["fits"]:
            raise ValueError("Insufficient free RAM or memory cap. Unload before changing settings.")
        self.close()
        self.options = updated

    def close(self):
        if self.engine:
            self.engine.close()
            self.engine = None

    def load(self):
        self.check()
        if self.engine is None:
            path = local.local_path(Path(self.spec["model"]))
            if path.drive or path.is_absolute():
                raise ValueError("Expected a relative model file.")
            plan = self.profile()
            self.engine = local.open_engine(self.root / path, plan, device_requested=plan["device"])
            say(f"  Loaded in {self.engine.load_ms} ms on {self.engine.device}")

    def run(self, text):
        self.load()
        s, start = self.spec, time.monotonic()
        first = None

        def stream(fragment, tokens):
            nonlocal first
            if first is None:
                first = round(1000 * (time.monotonic()-start))
            say(fragment, end="")

        task = s["contract"]
        instructions, examples = local._prompt_and_examples(task, s["examples"], s.get("example_format", "system"))
        header("Provisional output")
        try:
            fields, ms = local.infer(self.engine, task, instructions, text, s.get("temperature",0), 42,
                                     examples=examples, on_token=stream, max_tokens=s.get("max_output_tokens"))
        except (Exception, KeyboardInterrupt):
            self.close()
            raise
        say()
        tokens = self.engine.completion_tokens
        say(f"  Validated fields  /  first text {first} ms  /  {ms} ms  /  {tokens} tokens  /  peak {cpu.peak_mib()} MiB")
        proposal = fields if tool.is_multi_tool(task) else {"name":task["tool"]["name"], "input":fields}
        return json.dumps(proposal, indent=2, ensure_ascii=False)
