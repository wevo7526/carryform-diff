import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock
from contextlib import redirect_stdout

import carryform_diff
from carryform_tui import Companion, Recipe, Terminal, plain, read_file


class TerminalTests(unittest.TestCase):
    def test_entry_point_offline(self):
        with patch("sys.stdin",io.StringIO("/help\n/quit\n")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(carryform_diff.main(["tui"]),0)
            self.assertIn("/workflow",out.getvalue())
        self.assertNotIn("\x1b",plain("\x1b[31mbad"))

    def test_file_bounds_and_exclusive_save(self):
        with TemporaryDirectory() as folder:
            name = Path(folder)/"input file.md"
            name.write_bytes(b"x"*64001)
            with self.assertRaises(ValueError):
                read_file(str(name))
            name.write_bytes(b"hello")
            terminal = Terminal()
            with redirect_stdout(io.StringIO()):
                terminal.command("/file "+str(name))
            self.assertEqual(terminal.staged,"hello")
            terminal.result="reviewed"
            with self.assertRaises(FileExistsError):
                terminal.command("/save "+str(name))
            self.assertEqual(name.read_bytes(),b"hello")

    def test_recipe_checks_authority_even_when_loaded(self):
        recipe = Recipe.__new__(Recipe)
        recipe.engine = Mock()
        recipe.root = Path(".")
        with patch("carryform_tui.tool.authorize",side_effect=ValueError("expired")):
            with self.assertRaisesRegex(ValueError,"expired"):
                recipe.run("new input")
        recipe.engine.generate.assert_not_called()

    def test_shared_steps_use_exact_saved_models_and_files(self):
        terminal = Terminal()
        c = Mock(spec=Companion)
        c.status.return_value = {"files":[{"name":"notes.md","id":"a"}]}
        steps = [{"workflow":"handoff","target":"first","output":"one.md","task":"a"},
                 {"workflow":"planning","target":"second","output":"two.md","task":"b"}]
        c.do.side_effect = [{"flows":[{"title":"daily","steps":steps,"id":"saved"}]},
                            {"applied":True,"result":{"content":"notes"}},
                            {"id":"job"},{"state":"ready"},
                            {"state":"ready","output":"two.md","result":{"content":"done","check":"ready"}},
                            {}]
        terminal.engine=c
        with redirect_stdout(io.StringIO()):
            terminal.command("/workflow daily")
            terminal.command("/files notes.md")
            terminal.command("check release")
            terminal.command("/save")
        self.assertEqual(terminal.result,"done")
        self.assertEqual(terminal.staged,"")
        self.assertEqual(c.do.call_args_list[2].kwargs,
                         {"authorized":True,"flow":{"title":"daily","steps":steps},"source":"check release\n\nnotes"})
        c.do.assert_called_with("apply",id="job")

    def test_failed_run_never_applies(self):
        t = Terminal()
        t.engine=Mock(spec=Companion)
        t.engine.do.side_effect=[{"id":"a"},{"state":"failed"},{"state":"failed","error":"stopped"}]
        t.result="previous"
        with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
            t.run("run")
        self.assertFalse(t.result)
        self.assertFalse(any(call.args[0]=="apply" for call in t.engine.do.call_args_list))

    def test_settings_reject_routing_and_endpoint_changes(self):
        with self.assertRaises(ValueError):
            Recipe.__new__(Recipe).change("device","auto")
        with self.assertRaises(ValueError):
            Recipe.__new__(Recipe).change("endpoint","http://example.org")
        with self.assertRaises(ValueError):
            Companion("bad")
