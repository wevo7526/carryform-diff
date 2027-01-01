"""Synthetic terminal sessions. No profile, real models, console, or local clipboard."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from carryform_tui import Terminal, Companion, main

try:
    from prompt_toolkit.document import Document
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from prompt_toolkit.validation import ValidationError
except ModuleNotFoundError:
    create_pipe_input = None
else:
    from carryform_terminal.console import Console, Palette, SessionHistory, ValidInput, describe, hint


class TerminalState(unittest.TestCase):
    def test_workflow_model_list_is_read_only(self):
        term = Terminal()
        client = term.engine = Mock(spec=Companion)
        client.status.return_value = {"models":["red","blue"],"target":"red","active_target":"blue"}
        term.flow = {"title":"Pair", "steps":[{"workflow":"planning","target":"red"},
                                             {"workflow":"handoff","target":"blue"}]}
        with redirect_stdout(io.StringIO()) as log:
            term.command("/models")
        self.assertIn("blue  /  active",log.getvalue())
        self.assertIn("red  /  installed  /  default",log.getvalue())
        self.assertIn("02  handoff",log.getvalue())
        self.assertIn("blue",term.model_label())
        client.do.assert_not_called()

    def test_stream_never_saves_provisional_text(self):
        term = Terminal()
        term.editor = object()
        client = term.engine = Mock(spec=Companion)
        client.do.side_effect = [{"id":"a"},{"state":"ready","output":"plan.md",
                                               "result":{"content":"approved format","check":"ok"}}]
        with redirect_stdout(io.StringIO()):
            term.run("plan")
        client.watch.assert_called_once_with("a")
        self.assertEqual(term.result,"approved format")
        self.assertEqual([c.args[0] for c in client.do.call_args_list],["submit","get"])

    def test_interrupt_stream_cancels_only_submitted_job(self):
        term = Terminal()
        term.editor = object()
        client = term.engine = Mock(spec=Companion)
        client.do.return_value = {"id":"a"}
        client.watch.side_effect = KeyboardInterrupt
        with redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            term.run("plan")
        client.do.assert_called_with("cancel",id="a")
        self.assertFalse(term.result)

    def test_plain_pipes_keep_output_accessible(self):
        with patch("sys.stdin",io.StringIO("/models\n/help\n/quit\n")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--plain"]),0)
        self.assertIn("/connect",out.getvalue())
        self.assertNotIn("\033",out.getvalue())


@unittest.skipUnless(create_pipe_input,"interactive terminal dependencies not installed")
class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.term = Terminal()

    def offers(self,text):
        return [c.text for c in Palette(self.term).get_completions(Document(text),None)]

    def test_commands_follow_current_mode(self):
        self.assertIn("/repo ",self.offers("/rep"))
        self.assertNotIn("/apply",self.offers("/"))
        self.term.proposal = {"id":"a"}
        self.assertIn("/accept",self.offers("/"))
        self.assertNotIn("/connect",self.offers("/"))
        self.term.proposal = None
        self.term.workflow_names = ["Handbook","bad\x1b[0m"]
        self.assertEqual(["Handbook"],self.offers("/workflow "))

    def test_path_picker_names_only(self):
        self.term.repo = SimpleNamespace(files={"a b.py","bad\x1bname","aa.py","box/a.py"}, selected={"aa.py":None})
        self.assertEqual(self.offers("@a b"),["/add a b.py"])
        self.assertEqual(self.offers("/drop "),["/drop aa.py"])
        self.assertEqual(self.offers("/edit "),["/edit aa.py :: "])
        self.assertNotIn("/add bad\x1bname",self.offers("/add "))
        self.assertFalse(self.offers("/read a:1"))
        self.assertFalse(self.offers("explain @a"))

    def test_multiline_paste_and_cancel(self):
        with create_pipe_input() as inp:
            editor = Console(self.term,input=inp,output=DummyOutput())
            for keys, expected in [("first\x1b\rsecond\r","first\nsecond"),
                    ("\x1b[200~first\nsecond\x1b[201~\r","first\nsecond"),
                    ("/models\r","/models")]:
                inp.send_text(keys)
                self.assertEqual(editor.read(),expected)
            inp.send_text("unfinished\x03")
            with self.assertRaises(KeyboardInterrupt):
                editor.read()

    def test_history_and_controls(self):
        history = SessionHistory()
        for n in range(100):
            history.append_string(str(n))
        for s in ("/connect not-a-code","  /connect", "x"*5000):
            history.append_string(s)
        self.assertEqual(history.get_strings(),list(map(str,range(40,100))))
        for text in ("/apply\n/undo","/quit\nthen more","text\x1b]0;title","x"*64001):
            with self.assertRaises(ValidationError):
                ValidInput().validate(Document(text))
        ValidInput().validate(Document("/plan First\nSecond"))

    def test_discard_one_requires_fresh_review(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as log:
            root = Path(folder)
            for name in ("a.py","b.py"):
                (root/name).write_bytes(b"x = 1\n")
            subprocess.run(["git","init","-q"],cwd=root,check=True)
            subprocess.run(["git","add","."],cwd=root,check=True)
            cmd = self.term.command
            for line in ("/repo "+folder,"/add a.py","/add b.py","/replace 1 => 3","/changes"):
                cmd(line)
            self.assertEqual(log.getvalue().count("+1    "),2)
            cmd("/diff")
            with self.assertRaises(ValueError):
                cmd("/apply a.py")
            cmd("/discard b.py")
            self.assertEqual(self.offers("/diff "),["/diff a.py"])
            with self.assertRaises(ValueError):
                cmd("/apply")
            cmd("/diff")
            cmd("/apply")
            self.assertEqual((root/"a.py").read_bytes(),b"x = 3\n")
            self.assertEqual((root/"b.py").read_bytes(),b"x = 1\n")
            with self.assertRaises(ValueError):
                cmd("/undo a.py")

    def test_end_to_end_patch_review_with_typed_keys(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), create_pipe_input() as inp:
            root = Path(directory)
            file = root/"test example.py"
            file.write_bytes(b"x = 1\n")
            (root/".gitattributes").write_text("*.py -text\n")
            (root/".env").write_text("ignore")
            for args in (["init","-q"],["add","."]):
                subprocess.run(["git",*args],cwd=root,check=True)
            editor = self.term.editor = Console(self.term,input=inp,output=DummyOutput())

            def enter(text):
                inp.send_text(text+"\r")
                self.term.command(editor.read())

            enter("/repo "+str(root))
            self.assertNotIn("/add .env",self.offers("@"))
            enter("@test example.py")
            self.assertIn("1 file",describe(self.term)[1])
            enter("/replace 1 => 2")
            with self.assertRaises(ValueError):
                enter("/apply")
            self.assertEqual(file.read_bytes(),b"x = 1\n")
            enter("/changes")
            enter("/diff test example.py")
            with self.assertRaises(ValueError):
                enter("/apply")
            with self.assertRaises(ValueError):
                enter("/discard unknown.py")
            self.assertIn("test example.py",self.term.repo.pending)
            enter("/diff")
            self.assertIn("Reviewed",hint(self.term))
            enter("/check")
            enter("/apply")
            self.assertEqual(file.read_bytes(),b"x = 2\n")
            enter("/undo")
            self.assertEqual(file.read_bytes(),b"x = 1\n")
            enter("/leave")
            self.assertIsNone(self.term.repo)
