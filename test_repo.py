import io
import subprocess
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from carryform_repo import Repository
from carryform_tui import Terminal, Companion, main


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.original = b"\xef\xbb\xbfdef old():\r\n    return 1\r\n\r\nother = 3\r\n"
        self.module = self.root/"app.py"
        self.module.write_bytes(self.original)
        self.use = self.root/"tests/test_use.py"
        self.use.parent.mkdir()
        self.use.write_bytes(b"from app import old\nassert old() == 1\n")
        (self.root/".env").write_text("old secret")
        (self.root/"binary").write_bytes(b"\0old")
        for args in (["init","-q"],["add","."]):
            subprocess.run(["git",*args],cwd=self.root,check=True)
        self.repo = Repository(self.root/"tests")
        self.repo.add("app.py:1-2")
        self.repo.add("tests/test_use.py")

    def test_search_and_boundaries(self):
        self.assertEqual(len(list(self.repo.search("/find","old"))),3)
        self.assertIn("app.py:1-2  old",list(self.repo.search("/map","")))
        for bad in [".env","../app.py","untracked","binary","app.py:4-8","/app.py"]:
            with self.assertRaises(ValueError):
                self.repo.add(bad)
        self.module.unlink()
        try:
            self.module.symlink_to(self.use)
        except OSError:
            return  # Windows without permission to create symbolic links
        with self.assertRaises(ValueError):
            self.repo.read("app.py")

    def test_review_apply_and_undo(self):
        r = self.repo
        def cmd(line):
            r.command(line,lambda text:None,None)
        cmd("/replace old => better")
        with self.assertRaises(ValueError):
            cmd("/apply")
        cmd("/diff")
        cmd("/replace better => latest")
        with self.assertRaises(ValueError):
            cmd("/apply")
        cmd("/diff")
        cmd("/apply")
        self.assertEqual(self.module.read_bytes(),self.original.replace(b"old",b"latest"))
        self.assertIn(b"latest()",self.use.read_bytes())
        cmd("/undo")
        self.assertEqual(self.module.read_bytes(),self.original)
        self.assertIn(b"old()",self.use.read_bytes())

    def test_stale_batch_or_undo_cannot_clobber_edits(self):
        r = self.repo
        r.turn("coding","rename",lambda kind,task,text,n:text.replace("old","new"))
        r.reviewed = r.pending.copy()
        original = self.use.read_bytes()
        self.use.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            r.apply()
        self.assertEqual(self.original,self.module.read_bytes())
        self.use.write_bytes(original)
        r.apply()
        self.use.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            r.apply(undo=True)
        self.assertIn(b"new",self.module.read_bytes())

    def test_no_partial_apply_or_bad_python(self):
        r = self.repo
        with self.assertRaises(ValueError):
            r.stage({"app.py":"def broken(\n"})
        r.turn("coding","rename",lambda kind,task,text,n:text.replace("old","new"))
        r.reviewed = r.pending.copy()
        write = r.write
        def fail_second(name,*args):
            if name.startswith("tests/"):
                raise OSError("blocked")
            write(name,*args)
        with patch.object(r,"write",fail_second), self.assertRaises(OSError):
            r.apply()
        self.assertEqual(self.original,self.module.read_bytes())

    def test_paired_steps_pin_and_share_context(self):
        term = Terminal()
        term.repo = self.repo
        client = term.engine = Mock(spec=Companion)
        client.status.return_value = dict(target="pin",loaded=True,active_target="pin")
        specs = []
        def call(action,**kw):
            if action=="check-fit":
                return {"fits":True}
            if action=="submit":
                specs.append(kw["spec"])
                return {"id":"job"}
            return dict(state="ready",result=dict(content=specs[-1]["source"].replace("old","new"),execution={"target":"pin"}))
        client.do.side_effect = call
        with redirect_stdout(io.StringIO()):
            term.command("/implement rename")
            self.assertEqual(len(self.repo.pending),2)
            self.assertIn("tests/test_use.py",specs[0]["task"])
            self.assertNotIn("other =",str(specs))
            self.assertEqual(client.watch.call_count,2)
            client.status.return_value["target"]="different"
            with self.assertRaises(ValueError):
                term.command("/review")
            self.assertEqual(self.module.read_bytes(),self.original)

    def test_run_reviewed_map_with_selected_ranges_only(self):
        term = Terminal()
        client = term.engine = Mock(spec=Companion)
        client.status.return_value = {"recipe":None}
        step = dict(agent="reviewer",inputs=[0],tools=[],workflow="review",
                    output="review.md",target="local",task="Review changes.")
        flow = dict(title="Team review",steps=[step,dict(step,inputs=[1],agent="lead")])
        row = dict(id="test",state="ready",output="review.md",result=dict(content="Review",check="Ready"))
        client.do.side_effect = [{"flows":[flow]},{"id":"test"},row,row]
        term.staged="previous context"
        with redirect_stdout(io.StringIO()) as out:
            term.command("/repo "+str(self.root))
            term.command("/add app.py:1-2")
            term.command("/workflow Team review")
            term.command("/run Check totals")
            self.module.write_text("stale")
            with self.assertRaises(ValueError):
                term.command("/run")
        self.assertIn("lead · from step 1",out.getvalue())
        self.assertEqual(client.do.call_args_list[1].args,("run-workflow",))
        self.assertEqual(client.do.call_args_list[1].kwargs,dict(authorized=True,flow=flow,
            source="Check totals\n\napp.py:1\ndef old():\n    return 1\n"))
        self.assertEqual(client.do.call_count,4)

    def test_cli(self):
        with patch("sys.stdin",io.StringIO("/add app.py\n/map\n/quit\n")), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--repo",str(self.root)]),0)
            self.assertIn("app.py:1-2",out.getvalue())
