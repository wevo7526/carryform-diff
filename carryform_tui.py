"""Interactive, offline Carryform Local shell. No shell expansion or executable model output."""
import argparse
import getpass
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import time

import carryform_cpu as cpu
import carryform_local as local
import carryform_tool as tool
import carryform_repo as repo


def plain(value):
    # Untrusted file names and streamed output must not control the terminal.
    return "".join(c for c in str(value) if c.isprintable() or c in "\n\t")


def say(value="", *, color="0", end="\n"):
    text = plain(value)
    if sys.stdout.isatty() and "NO_COLOR" not in os.environ and (os.name != "nt" or os.getenv("WT_SESSION")):
        text = f"\033[{color}m{text}\033[0m"
    print(text, end=end, flush=True)


def header(label):
    width = min(76, shutil.get_terminal_size().columns - 2)
    say("\n  " + label + "  " + "-" * max(0, width - len(label) - 4), color="1;32")


def read_file(value):
    path = local.local_path(Path(value).expanduser())
    if not value or not path.is_file():
        raise ValueError("Choose one authorized local text file.")
    with path.open("rb") as f:
        data = f.read(64001)
    if len(data) > 64000 or b"\x00" in data:
        raise ValueError("Use a UTF-8 text file up to 64 KB.")
    return data.decode("utf-8-sig")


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


class Companion:
    """Optional local-only client. Never use system proxies, redirects or stored credentials."""
    def __init__(self, code):
        if not re.fullmatch(r"[A-Za-z0-9_-]{24}",code):
            raise ValueError("Copy a fresh Companion code.")
        self.token = ""
        self.session = code
        self.session = self.call("pair", {})["session"]
        self.status()

    def call(self, path, body=None):
        conn = HTTPConnection("127.0.0.1", 3479, timeout=30)
        try:
            headers = {"X-Carryform-Client":"terminal", "X-Session":self.session,
                       "Content-Type":"application/json","X-Carryform":self.token}
            conn.request("GET" if body is None else "POST", "/_carryform/"+path,
                         None if body is None else json.dumps(body), headers)
            response = conn.getresponse()
            if response.status == 403:
                raise ValueError("Pairing expired or revoked. Use /connect with a new code.")
            data = json.loads(response.read(8*1024*1024))
            if response.status != 200:
                raise ValueError(data.get("error","Companion unavailable."))
            return data
        finally:
            conn.close()

    def status(self):
        state = self.call("work")
        self.token = state["token"]
        return state

    def do(self, action, **payload):
        return self.call("work",dict(action=action,**payload))

    def watch(self, uid):
        """Show provisional text. Only /get supplies the final validated result."""
        conn = HTTPConnection("127.0.0.1", 3479, timeout=30)
        try:
            conn.request("POST","/_carryform/work",json.dumps(dict(action="stream",id=uid)),
                         {"X-Carryform-Client":"terminal","X-Session":self.session,"X-Carryform":self.token,
                          "Content-Type":"application/json","Accept":"text/event-stream"})
            stream = conn.getresponse()
            if stream.status != 200 or stream.getheader("Content-Type","").split(";")[0]!="text/event-stream":
                raise ValueError("Stream unavailable. Use /show "+uid+" before retrying.")
            while line := stream.readline(1024*1024):
                if not line.startswith(b"data: "):
                    continue
                event = json.loads(line[6:])
                if event.get("id")!=uid:
                    raise ValueError("Unexpected job in stream.")
                if event.get("text"):
                    say(event["text"],end="",color="90")
                if event["state"] in ("ready","failed","cancelled"):
                    say()
                    return
            raise ValueError("Stream ended. Check /history before retrying.")
        finally:
            conn.close()

    def close(self):
        try:
            self.call("disconnect",{})
        except (OSError, ValueError, HTTPException):
            pass


TASKS = {"planning":"plan.md", "review":"review.md", "handoff":"handoff.md",
         "strategy":"decision.md", "coding":"module.py", "migrated":"proposal.json"}
HELP = """
  /open DIR           Open an authorized fitted recipe (local.json)
  /connect            Pair with a running Companion using a new code
  /repo PATH          Work with a trusted Git checkout
  /workflow [NAME]    List or select a task or saved sequence in Companion
  /code [FILE.py]     Start editing Python in Companion
  /review [QUESTION]  Review the selected source without replacing it
  /diff  /status      Inspect a proposed patch or current session
  /accept  /discard   Save to Companion or keep the previous source
  /resume ID          Reopen a Python proposal from history
  /file PATH          Stage one local UTF-8 file for the next turn
  /files [NAME]       List or attach a file from the shared workspace
  /paste              Enter multiple lines and finish with a single dot
  /clear              Discard staged input and the current result
  /hardware           Show RAM, CPU, device, model and context
  /set KEY VALUE      threads, device or kv_type. Direct mode adds gpu_layers and budget
  /load  /unload      Load the selected model or release idle memory
  /history  /show ID  List or open a task from Companion
  /replay             Compare fitted settings with approved cases in direct mode
  /save [PATH]        Save to the workspace, or write a new local file
  /quit               Close the session. Ctrl+C interrupts a run
  Type a task and press Enter to run the selected workflow locally."""


class Terminal:
    def __init__(self):
        self.engine = None
        self.repo = self.direct = None
        self.task = "planning"
        self.flow = None
        self.clear()

    def clear(self):
        self.staged = self.result = self.job = ""
        self.filename = "module.py"
        self.proposal = None

    def code(self, path):
        self.companion()
        source = read_file(path) if path else self.staged
        name = Path(path).name if path else self.filename
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,94}\.py",name):
            raise ValueError("Choose a Python file with a simple .py name.")
        self.clear()
        self.staged,self.filename = source,name
        self.task,self.flow = "coding",None
        header("CODE   /   "+name)
        say("  Describe an edit or /review the file. /accept saves only in Companion.")

    def present(self, row):
        if (row.get("workflow")!="coding" or row.get("state")!="ready" or not row["output"].endswith(".py")):
            raise ValueError(row.get("error") or "Choose a completed Python edit.")
        self.flow,self.task,self.filename = None,"coding",row["output"]
        self.job,self.result = row["id"],row["result"]["content"]
        self.staged = self.result if row["applied"] else row["request"]["source"]
        self.proposal = None if row["applied"] else row
        header(self.filename+"   /   "+("saved" if row["applied"] else "proposed"))
        self.diff()
        if self.proposal:
            say("  /accept  save to workspace    /discard  keep previous source")

    def diff(self):
        change = self.proposal and self.proposal["result"].get("patch")
        if change:
            for line in change.splitlines():
                say(line,color="32" if line.startswith("+") else "31" if line.startswith("-") else "0")
        else:
            say(self.result or self.staged or "  No source selected.")

    def coding_turn(self, text, review=False):
        if review and not self.staged.strip():
            raise ValueError("Attach source before requesting a review.")
        client = self.companion()
        self.result = self.job = ""
        spec = dict(workflow="review" if review else "coding",task=text,
                    source=self.staged,output="review.md" if review else self.filename)
        uid = client.do("submit",authorized=True,spec=spec)["id"]
        say(f"  {self.filename}  /  {uid}  /  provisional output · Ctrl+C cancels",color="32")
        try:
            client.watch(uid)
            if review:
                self.show(uid)
            else:
                self.present(client.do("get",id=uid))
        except KeyboardInterrupt:
            client.do("cancel",id=uid)
            raise

    def generate(self, kind, goal, source, name):
        if self.direct:
            instruction = {"planning":"Plan the requested codebase change. Give concrete steps and tests.",
                "review":"Review the supplied changes or sources for defects and missing tests.",
                "coding":"Return only the complete replacement for the selected code. No explanations. Preserve unrelated code."}[kind]
            say(f"  {self.repo.target}  /  {name or kind}  /  draft",color="32")
            answer = self.direct.complete(instruction,goal+"\n\nSelected text:\n"+source,512,
                on_token=lambda text,count:say(text,end="",color="90"))
            say()
            block = re.fullmatch(r"\x60{3}[^\n]*\n(.*?)\n\x60{3}",answer,re.DOTALL)
            return block[1] if block else answer
        client = self.companion()
        if name and not name.endswith(".py"):
            raise ValueError("Paired edits require Python. Use /replace or direct --model for other languages.")
        status = client.status()
        if not status["loaded"]:
            raise ValueError("Use /load and wait for the installed model.")
        if self.repo.target is None:
            self.repo.target = status["target"]
        if self.repo.target != status["target"] or status.get("active_target") != self.repo.target:
            raise ValueError("Model changed. Reopen the repository to use the new model.")
        spec = dict(workflow=kind,task=goal,source=source,output=TASKS[kind])
        if not client.do("check-fit",authorized=True,spec=spec)["fits"]:
            raise ValueError("Input exceeds context. Narrow the selection with /add PATH:START-END.")
        uid = client.do("submit",authorized=True,spec=spec)["id"]
        say(f"  {name or kind}  /  {self.repo.target}  /  {uid}  /  draft",color="32")
        try:
            client.watch(uid)
            job = client.do("get",id=uid)
        except KeyboardInterrupt:
            client.do("cancel",id=uid)
            raise
        if job["state"]!="ready":
            raise ValueError(job.get("error") or "No completed output.")
        if job["result"]["execution"]["target"] != self.repo.target:
            raise ValueError("Unexpected execution model. Discarded the response.")
        return job["result"]["content"]

    def switch(self, engine):
        if self.engine:
            self.engine.close()
        self.engine = engine
        self.flow = None
        self.task = "migrated" if isinstance(engine,Recipe) else "planning"
        self.clear()
        self.status()

    def companion(self):
        if not isinstance(self.engine,Companion):
            raise ValueError("Use /connect for the shared workspace.")
        return self.engine

    def status(self):
        header("Local inference")
        if isinstance(self.engine,Companion):
            s = self.engine.status()
            h = s.get("machine",{})
            say(f"  {h.get('cores','?')} cores  /  {h.get('available','?')} MiB free  /  {h.get('process','?')} MiB worker")
            say(f"  {s['target']}  /  {s.get('effective_device') or s['device']}  /  {'loaded' if s['loaded'] else 'loading' if s['loading'] else 'idle'}")
            say(f"  {s['threads']} threads  /  {s['context']} context  /  {s['kv_type']} KV  /  retain through {s['retain_until']}")
            if s.get("load_error"):
                say(s["load_error"],color="31")
            return
        say(f"  {platform.system()} {platform.machine()}  /  {os.cpu_count() or '?'} logical CPUs")
        if self.engine:
            self.engine.check()
            s = self.engine.profile()
            say(f"  {s['target']}  /  {s['device']}  /  {s['gpu_layers']} layers offloaded  /  {'loaded' if self.engine.engine else 'idle'}")
            say(f"  {s['threads']} threads  /  {s['context']} context  /  {s['kv_type']} KV  /  {s['estimated_mib']} MiB estimated")
            say(f"  {s['available_mib']} MiB free  /  {s['usable_mib']} MiB after reserve and cap")
        else:
            info = cpu.detect_device()
            say("  "+(info["accelerator"] or "CPU")+"  /  use /open DIR or /connect")

    def workflow(self, name):
        if isinstance(self.engine,Recipe):
            if name:
                raise ValueError("The fitted task is fixed. Use /open to change recipes.")
            say("  "+str(self.engine.spec["target"])+"  /  fitted task "+self.engine.identity[:12])
            return
        client = self.companion()
        available = list(TASKS)
        if not client.status().get("recipe"):
            available.remove("migrated")
        flows = client.do("workflows")["flows"]
        if not name:
            say("  "+", ".join(available))
            for row in flows:
                say("  "+row["title"]+"  /  "+" > ".join(s["workflow"]+" @ "+s["target"] for s in row["steps"]))
            return
        if name in available:
            self.task, self.flow = name, None
        else:
            found = next((f for f in flows if f["title"]==name), None)
            if not found:
                raise ValueError("Use /workflow to list exact names.")
            self.flow = {"title":name,"steps":found["steps"]}
            for n, step in enumerate(self.flow["steps"],1):
                say(f"  {n}. {step['workflow']} @ {step['target']} -> {step['output']}   {step['task']}")
                if "agent" in step:
                    inputs = ", ".join("task" if i==0 else f"step {i}" for i in step["inputs"])
                    say(f"     {step['agent']} · from {inputs} · tools: "+(", ".join(step["tools"]) or "none"))

    def settings(self, command, arg):
        key, _, value = arg.partition(" ")
        if not self.engine:
            raise ValueError("Use /open DIR or /connect first.")
        if isinstance(self.engine,Recipe):
            if command=="/set":
                self.engine.change(key,value)
            else:
                (self.engine.load if command=="/load" else self.engine.close)()
        else:
            c = self.companion()
            s = c.status()
            if command=="/set":
                if key not in ("threads","device","kv_type") or key=="device" and value not in ("cpu","cuda","metal"):
                    raise ValueError("Choose threads, device (cpu, cuda, metal) or kv_type (q8, q4, f16).")
                settings = {k:s[k] for k in ("target","threads","device","kv_type")}
                settings[key] = int(value) if key=="threads" else value
                c.do("configure",**settings)
            elif command=="/load":
                c.do("prime",workflow=self.task)
            else:
                c.do("unload")
        self.status()

    def show(self, uid):
        job = self.companion().do("get",id=uid)
        if job["state"] != "ready":
            raise ValueError(job.get("error") or job["state"])
        self.job = uid
        self.result = job["result"]["content"]
        say(self.result)
        say(f"  {job['output']}  /  {job.get('ms')} ms  /  {job['result']['check']}")

    def run(self, text):
        if self.proposal:
            raise ValueError("Use /accept or /discard before another request.")
        if self.task=="coding" and not self.flow:
            return self.coding_turn(text)
        combined = "\n\n".join(x for x in (text,self.staged) if x)
        if not combined.strip():
            raise ValueError("Type a task or attach input.")
        self.result = self.job = ""
        if isinstance(self.engine,Recipe):
            self.result = self.engine.run(combined)
            self.staged = ""
            return
        client = self.companion()
        if self.flow:
            row = client.do("run-workflow", authorized=True, flow=self.flow, source=combined)
        else:
            fitted = self.task=="migrated"
            spec = dict(workflow=self.task,output=TASKS[self.task],
                        task=combined if fitted else text,source="" if fitted else self.staged)
            row = client.do("submit",authorized=True,spec=spec)
        uid = row["id"]
        say(f"  Running {uid}  /  Ctrl+C to cancel",color="32")
        try:
            while True:
                job = client.do("get",id=uid)
                if job["state"] not in ("queued","running"):
                    break
                time.sleep(.4)
        except KeyboardInterrupt:
            client.do("cancel",id=uid)
            raise
        self.show(uid)
        self.staged = ""

    def command(self, line):
        key, _, arg = line.strip().partition(" ")
        arg = arg.strip()
        if self.proposal and key in ("/repo","/file","/files","/workflow","/resume","/show","/open","/connect","/review","/code"):
            raise ValueError("Use /accept or /discard before switching context.")
        if key in ("/quit","/exit"):
            return False
        if self.repo and key=="/leave":
            if self.repo.pending:
                raise ValueError("First /apply or /discard the pending edits.")
            if self.direct:
                self.direct.close()
            self.direct = self.repo = None
        elif self.repo and key=="/help":
            say(repo.HELP)
        elif self.repo and not self.direct and key=="/workflow":
            self.flow = None
            self.workflow(arg)
            if arg and not self.flow:
                raise ValueError("Choose a saved sequence for /run. Use /plan or /review for one step.")
        elif self.repo and not self.direct and key=="/run":
            if not self.flow or not self.repo.selected:
                raise ValueError("Select a saved /workflow NAME and /add files before /run.")
            self.repo.guard({n:s.original for n,s in self.repo.selected.items()})
            source = "\n\n".join(filter(None,(arg,self.repo.context())))
            if len(source)>64000:
                raise ValueError("Select shorter ranges for this workflow.")
            say(f"  {self.flow['title']} · {len(self.flow['steps'])} steps · {len(source)} characters")
            self.run(source)
        elif self.repo and (self.direct or key not in ("/connect","/hardware","/history","/show","/load","/unload")):
            self.repo.command(line,say,self.generate)
        elif key=="/repo":
            if isinstance(self.engine,Recipe) or not arg:
                raise ValueError("Start a new session with tui --repo PATH.")
            self.repo = repo.Repository(local.local_path(Path(arg)))
            self.clear()
            self.task,self.flow = "planning",None
            header("REPOSITORY   /   "+self.repo.root.name)
            say("  Only select authorized text. Model requests include paths and selections in local history.")
            say(repo.HELP)
        elif key == "/help":
            say(HELP)
        elif key == "/open":
            self.switch(Recipe(arg))
        elif key == "/connect":
            if arg or not sys.stdin.isatty():
                raise ValueError("Type /connect alone in an interactive terminal. Never put a code in a command.")
            self.switch(Companion(getpass.getpass("  One-time Companion code: ").strip()))
        elif key == "/replay":
            if not isinstance(self.engine,Recipe):
                raise ValueError("Open a fitted recipe with /open DIR for approved replay.")
            self.engine.check()
            self.engine.close()
            say("  Replaying the fitted recipe. Session-only overrides are excluded.")
            device = self.engine.spec.get("device", "cpu")
            if device not in ("cpu","cuda","metal") or self.engine.spec.get("gpu_layers")==0:
                if self.engine.spec.get("gpu_layers") != 0:
                    raise ValueError("Replay requires a fitted device.")
                device = "cpu"
            report, code = local.execute(local.arguments(["replay",str(self.engine.root),"--device",device]))
            say(f"  {report['source']} {report['before']}/{report['fields']}  /  "
                f"{report['target']} {report['after']}/{report['fields']}  /  "
                f"{report['exact_cases']}/{report['cases']} exact cases")
            for change in report["changes"][:30]:
                say(f"  {change['change'].upper():6}  {change['id']} / {change['field']}")
            if code or report["exact_cases"] != report["cases"]:
                raise ValueError("HOLD - review changed decisions or remaining errors.")
            say("  Replay passed on these cases only.")
        elif key == "/code":
            self.code(arg)
        elif key == "/resume":
            self.present(self.companion().do("get",id=arg))
        elif key == "/review":
            if self.task!="coding" or self.flow:
                raise ValueError("Use /code to select a Python session.")
            self.coding_turn(arg or "Review correctness and suggest regression tests.",review=True)
        elif key == "/status":
            self.status()
            if self.task=="coding" and not self.flow:
                say(f"  {self.filename}  /  {len(self.staged)} characters  /  "+
                    ("pending review" if self.proposal else "ready"))
        elif key == "/diff":
            self.diff()
        elif key in ("/accept","/discard"):
            if not self.proposal:
                raise ValueError("No pending edit.")
            if key=="/accept":
                self.companion().do("apply",id=self.proposal["id"])
                self.staged = self.result
                say("  Saved "+self.filename+" in Companion. Continue editing this revision.")
            else:
                self.result = self.job = ""
                say("  Previous source retained.")
            self.proposal = None
        elif key == "/workflow":
            self.workflow(arg)
        elif key == "/hardware":
            self.status()
        elif key in ("/set","/load","/unload"):
            self.settings(key,arg)
        elif key == "/file":
            if self.task=="coding" and not self.flow:
                self.code(arg)
                return True
            self.staged = read_file(arg)
            self.filename = Path(arg).name if arg.endswith(".py") else "module.py"
            say(f"  Staged {len(self.staged)} characters for the next run.")
        elif key == "/files":
            c = self.companion()
            files = c.status()["files"]
            if not arg:
                say("  "+"\n  ".join(f["name"] for f in files) if files else "  No saved files yet.")
            else:
                item = next((f for f in files if f["name"]==arg),None)
                if not item:
                    raise ValueError("Use /files to list exact names.")
                row = c.do("get",id=item["id"])
                if not row["applied"]:
                    raise ValueError("File changed. Choose it again.")
                if self.task=="coding" and not self.flow and not arg.endswith(".py"):
                    raise ValueError("Choose a .py file for editing.")
                self.filename = arg if arg.endswith(".py") else "module.py"
                self.staged = row["result"]["content"]
                self.result = self.job = ""
                say("  Attached "+arg)
        elif key == "/history":
            for row in self.companion().status()["jobs"][:15]:
                say(f"  {row['id']}  {row['state']:<10} {row['output']}")
        elif key == "/show":
            self.show(arg)
        elif key == "/save":
            if self.proposal and not arg:
                return self.command("/accept")
            if not self.result:
                raise ValueError("No completed result.")
            if isinstance(self.engine,Recipe):
                self.engine.check()
            elif isinstance(self.engine,Companion):
                self.engine.status()
            if arg:
                with local.local_path(Path(arg).expanduser()).open("x",encoding="utf-8") as f:
                    f.write(self.result if self.result.endswith("\n") else self.result+"\n")
                say("  Wrote "+arg)
            else:
                self.companion().do("apply",id=self.job)
                say("  Saved to workspace.")
        elif key == "/clear":
            self.clear()
        elif key.startswith("/"):
            raise ValueError("Unknown command. Type /help.")
        else:
            if key == "":
                return True
            self.run(line)
        return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,help="existing fitted local recipe")
    parser.add_argument("--code",nargs="?",const="",metavar="FILE.py",help="pair and start an edit session")
    parser.add_argument("--repo",type=Path,help="trusted Git checkout for repository tools")
    parser.add_argument("--model",type=Path,help="existing local GGUF for direct repository inference")
    parser.add_argument("--target",choices=sorted(cpu.TARGETS),help="verified model identity for --model")
    args = parser.parse_args(argv)
    if sum(x is not None for x in (args.directory,args.code,args.repo)) > 1:
        parser.error("Choose a recipe directory, --repo or --code.")
    if bool(args.model)!=bool(args.target) or (args.model and not args.repo):
        parser.error("Use --model and --target together with --repo.")
    term = Terminal()
    header("CARRYFORM   /   LOCAL")
    say("  Workflows on this machine    /help commands    /quit exit")
    say("  Use /open DIR for a fitted GGUF or /connect to join a workspace.")
    failed = False
    try:
        while True:
            try:
                if args.repo is not None:
                    path, args.repo = args.repo, None
                    term.command("/repo "+str(path))
                    if args.model:
                        term.repo.target = args.target
                        plan = cpu.plan(args.target,*cpu.host(),context=2048,device="cpu",kv_type="q8",max_output_tokens=512)
                        term.direct = local.open_engine(args.model,plan,device_requested="cpu")
                        say("  Direct CPU · "+args.target+" · 2,048 context")
                if args.code is not None:
                    path, args.code = args.code, None
                    term.command("/connect")
                    term.code(path)
                if args.directory is not None:
                    directory, args.directory = args.directory, None
                    term.switch(Recipe(directory))
                name = term.flow["title"] if term.flow else term.task if term.engine else "local"
                if name=="coding" and not term.flow:
                    name = term.filename+(" · review" if term.proposal else "")
                count = f" +{len(term.staged)}" if term.staged else ""
                if term.repo:
                    name = term.repo.root.name
                    count = f" · {len(term.repo.selected)} selected · {len(term.repo.pending)} changes"
                line = input("\n  "+plain(name)+count+" > ")
                if line.strip()=="/paste":
                    say("  Finish with a single dot on its own line.")
                    lines = []
                    while (part:=input("  | "))!=".":
                        lines.append(part)
                    if term.repo:
                        term.repo.command("/plan "+"\n".join(lines),say,term.generate)
                    else:
                        term.run("\n".join(lines))
                elif not term.command(line):
                    break
            except KeyboardInterrupt:
                say("\n  Interrupted. Check /history for any submitted task.")
            except EOFError:
                break
            except (ValueError, RuntimeError, OSError, HTTPException, KeyError, TypeError) as exc:
                say("  "+str(exc),color="31")
                if args.model and not term.direct:
                    return 1
                failed = True
    finally:
        if term.direct:
            term.direct.close()
        if term.engine:
            term.engine.close()
    return int(failed and not sys.stdin.isatty())


if __name__ == "__main__":
    sys.exit(main())
