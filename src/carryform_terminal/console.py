"""Interactive editor. Only explicit submits go to the existing command interpreter."""
from heapq import nsmallest
import os
import shutil

from prompt_toolkit import PromptSession, print_formatted_text
from prompt_toolkit.application import get_app
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.filters import has_completions
from prompt_toolkit.validation import Validator, ValidationError

from .output import plain

# The palette is deliberately static. Typing never starts a model or reads a file.
COMMON = {
    "help":"Show all commands", "status":"Inspect this session", "models":"List local models and workflow pins",
    "quit":"End the session", "paste":"Read lines until a single dot",
}
PAIR = {
    "connect":"Pair with a local Companion", "hardware":"Inspect device and context",
    "load":"Load the selected model", "unload":"Release idle memory",
    "history":"List local jobs", "show":"Open a completed job", "workflow":"Choose a saved workflow",
}
TASK = {
    "repo":"Open a trusted Git checkout", "open":"Open a fitted recipe", "code":"Edit a Python file",
    "file":"Stage one text file", "files":"Browse saved workspace files", "review":"Review staged code",
    "resume":"Reopen a saved edit", "save":"Save the result", "clear":"Reset staged input and result",
    "set":"Adjust device settings", "replay":"Check fitted settings against approved cases",
}
REPO = {
    "add":"Select a tracked file or range", "tree":"Browse tracked paths", "read":"Read numbered lines",
    "drop":"Remove a selection", "context":"List selected ranges", "find":"Search eligible text",
    "map":"Find Python symbols", "more":"Next page of results", "plan":"Plan with selected context",
    "edit":"Propose one edit", "implement":"Propose changes across the selection",
    "replace":"Stage a literal substitution", "review":"Review the diff or selected code",
    "changes":"Show lines added and removed by file", "diff":"Inspect a file or the whole patch", "check":"Check selected Python and JSON",
    "apply":"Write reviewed changes", "discard":"Drop pending changes", "undo":"Reverse the last batch",
    "leave":"Close this checkout",
}
NEED_ARGUMENT = {"repo","open","file","show","set","resume","read","add","drop","edit",
                 "implement","replace","find","plan"}
PATH_COMMANDS = {"/add","/read","/drop","/edit","/diff","/discard"}
STYLE = Style.from_dict({
    "brand":"bold #26ad7c", "muted":"#81938e", "mode":"bold #26ad7c", "attention":"bold #d99132",
    "bottom-toolbar":"bg:default nounderline", "bottom-toolbar.text":"#81938e nounderline",
    "prompt":"bold #26ad7c", "placeholder":"#81938e", "validation-toolbar":"#f5d7a2 bg:#3c2b17",
    "completion-menu.completion":"bg:#17382e #eafff3",
    "completion-menu.completion.current":"bg:#bcf4d2 #073828 bold",
    "completion-menu.meta.completion":"bg:#17382e #bed6ca",
    "completion-menu.meta.completion.current":"bg:#bcf4d2 #073828",
})


def safe(value):
    return plain(value).replace("\n"," ").replace("\t"," ")


def commands(term):
    if term.repo:
        extra = {} if term.direct else {**PAIR, "run":"Run the selected sequence"}
        return {**REPO, **extra, **COMMON}
    if term.proposal:
        return {"diff":"See the current patch", "accept":"Save in Companion", "discard":"Keep the previous file",
                "save":"Save the proposal", **COMMON}
    if getattr(term.engine,"spec",None):
        return {**{k:TASK[k] for k in ("file","save","set","open","replay","clear")},
                **{k:PAIR[k] for k in ("hardware","load","unload")}, **COMMON}
    return {**PAIR, **TASK, **COMMON}


class Palette(Completer):
    def __init__(self, term):
        self.term = term

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if document.text_after_cursor or "\n" in text:
            return
        cmd, sep, arg = text.partition(" ")
        names = commands(self.term)
        if not sep and (cmd.startswith("/") or not text):
            needle = cmd[1:].casefold()
            for name, desc in sorted(names.items(),key=lambda row:not row[0].startswith(needle)):
                if needle in name or needle in desc.casefold():
                    yield Completion("/"+name+(" " if name in NEED_ARGUMENT else ""), -len(text),
                                     display="/"+name, display_meta=desc)
            return
        if cmd == "/workflow" and sep and "workflow" in names:
            for name in self.term.workflow_names:
                if arg.casefold() in name.casefold() and name.isprintable():
                    yield Completion(name,-len(arg),display_meta="available at last refresh")
            return
        if not self.term.repo:
            return
        if text.startswith("@"):
            cmd, arg = "/add", text[1:]
        if cmd not in PATH_COMMANDS or ":" in arg:
            return
        repo = self.term.repo
        paths = repo.selected if cmd in ("/drop","/edit") else repo.files
        if cmd in ("/diff","/discard"):
            paths = repo.pending
        needle = arg.casefold()
        def score(path):
            base = path.rsplit("/",1)[-1].casefold()
            return (not base.startswith(needle),not path.casefold().startswith(needle),len(path),path)
        matches = (p for p in paths if needle in p.casefold() and p.isprintable() and p.strip()==p)
        for path in nsmallest(30,matches,key=score):
            choice = cmd+" "+path+(" :: " if cmd=="/edit" else "")
            yield Completion(choice,-len(text),display=path,display_meta="selected" if path in repo.selected else "tracked")


class SessionHistory(InMemoryHistory):
    """Never save prompts on disk. Pairing is read separately without echo."""
    def append_string(self, string):
        text = string.strip()
        if not text or text.startswith("/connect") or len(text)>4096:
            return
        super().append_string(string)
        del self._storage[:-60]
        del self._loaded_strings[60:]


class ValidInput(Validator):
    def validate(self, document):
        text = document.text
        if len(text)>64000 or plain(text)!=text:
            raise ValidationError(message="Use up to 64,000 characters without terminal controls.")
        key = text.strip().split(maxsplit=1)
        if "\n" in text and key and key[0].startswith("/") and key[0] not in (
                "/plan","/review","/edit","/implement","/run"):
            raise ValidationError(message="Submit one command at a time. Ctrl+U clears the line.")


def describe(term):
    repo = term.repo
    if repo:
        chars = sum(len(repo.current(name)) for name in repo.selected)
        scope = f"{len(repo.selected)} {'file' if len(repo.selected)==1 else 'files'} · {chars:,} chars"
        activity = f"{len(repo.pending)} pending" if repo.pending else "no edits"
        return safe(repo.root.name), scope, activity
    if term.flow:
        return safe(term.flow["title"]), f"{len(term.flow['steps'])} steps", f"{len(term.staged):,} chars"
    if term.task=="coding":
        return safe(term.filename), f"{len(term.staged):,} chars", "review edit" if term.proposal else "code"
    return (term.task if term.engine else "local"), f"{len(term.staged):,} chars", "draft ready" if term.result else ""


def hint(term):
    if term.repo:
        if term.repo.pending and term.repo.pending == term.repo.reviewed:
            return "Reviewed   /apply write changes   /discard keep originals   /check syntax"
        if term.repo.pending:
            return "/changes summary   /diff review all   /check syntax   /discard"
        if term.repo.selected:
            return "/plan   /edit   /review   /context   @ add a file"
        return "@ find a file   /tree browse   /add path:lines"
    if term.proposal:
        return "/diff to review   /accept to save in Companion   /discard"
    if term.engine:
        return "Enter a task   /models   /status   /help"
    return "Ready   /help for commands   Ctrl+R to search this session"


def bindings():
    keys = KeyBindings()

    @keys.add("c-m")
    def submit(event):
        buf = event.current_buffer
        if buf.complete_state and buf.complete_state.current_completion:
            buf.apply_completion(buf.complete_state.current_completion)
        else:
            buf.validate_and_handle()

    @keys.add("escape", "enter")
    @keys.add("c-j")
    def newline(event):
        event.current_buffer.insert_text("\n")

    @keys.add("tab")
    @keys.add("c-space")
    def complete(event):
        buf = event.current_buffer
        if buf.complete_state and buf.complete_state.completions:
            match = buf.complete_state.current_completion or buf.complete_state.completions[0]
            buf.apply_completion(match)
        else:
            buf.start_completion(select_first=True)

    @keys.add("escape",filter=has_completions)
    def cancel(event):
        event.current_buffer.cancel_completion()

    @keys.add("f2")
    @keys.add("f3")
    def inspect(event):
        buf = event.current_buffer
        if not buf.text:
            buf.insert_text("/status" if event.key_sequence[0].key=="f2" else "/diff")

    return keys


class Console:
    def __init__(self, term, **io):
        self.term = term
        self.style = Style.from_dict({}) if "NO_COLOR" in os.environ else STYLE
        self.session = PromptSession(
            multiline=True, key_bindings=bindings(), completer=Palette(term), history=SessionHistory(),
            validator=ValidInput(), validate_while_typing=False, complete_while_typing=True,
            reserve_space_for_menu=5, bottom_toolbar=self.toolbar, prompt_continuation="  │ ",
            enable_system_prompt=False, enable_suspend=False, enable_open_in_editor=False,
            style=self.style, color_depth=ColorDepth.DEPTH_1_BIT if "NO_COLOR" in os.environ else None, **io)

    def welcome(self):
        width = min(shutil.get_terminal_size().columns-4,76)
        title = "  Carryform  /  Local"
        print_formatted_text(FormattedText([
            ("class:brand","\n"+title), ("class:muted","  "+"─"*max(0,width-len(title)-2)),
            ("", "\n\n  Work with a local project\n"),
            ("class:brand","  /repo .    "), ("","Browse this Git checkout\n"),
            ("class:brand","  /connect   "), ("","Pair with Companion\n"),
            ("class:brand","  /open      "), ("","Open a fitted recipe\n"),
            ("class:muted","\n  / commands   Tab complete   Alt+Enter new line   Ctrl+C cancel")
        ]),style=self.style)

    def patch(self, value):
        # Render the entire diff, including context and removed lines. Repository marks
        # the exact batch reviewed only after this function returns successfully.
        lines = value.splitlines()
        if "NO_COLOR" in os.environ:
            print(plain(value))
            return
        if not lines:
            return
        parts = []
        for line in lines:
            if line.startswith(("--- a/","+++ b/")):
                style = "bold #29af81"
            elif line.startswith("@@"):
                style = "#86a5ce"
            elif line.startswith("+"):
                style = "#42b983"
            elif line.startswith("-"):
                style = "#dc725e"
            else:
                style = ""
            parts.append((style,plain(line)+"\n"))
        print_formatted_text(FormattedText(parts),output=self.session.output,end="")

    def toolbar(self):
        name, scope, activity = describe(self.term)
        model = safe(self.term.model_label())
        pieces = [name, model, scope, activity]
        width = get_app().output.get_size().columns
        status = "  ·  ".join(s for s in pieces if s)
        return FormattedText([("class:mode","  "+status[:max(1,width-4)])])

    def read(self):
        if self.term.repo and self.term.repo.selected:
            files = self.term.repo.selected
            badges = [("* " if n in self.term.repo.pending else "")+safe(n) for n in files]
            width = shutil.get_terminal_size().columns
            names = "   ·   ".join(badges)
            if len(names)>width-9:
                names = names[:max(8,width-10)]+"…"
            print_formatted_text(FormattedText([("class:mode","  @ "+names)]),style=self.style,
                                 output=self.session.output)
        lead = [("class:muted","\n  "+hint(self.term)+"\n"),("class:prompt","  ❯ ")]
        value = self.session.prompt(FormattedText(lead),
            placeholder=FormattedText([("class:placeholder","Type a task or / for commands")]))
        if value.startswith("@") and self.term.repo:
            return "/add "+value[1:]
        return value
