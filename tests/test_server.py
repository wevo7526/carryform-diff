"""Local server boundary checks without native code or weights."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json

import carryform_cpu as cpu
import carryform_server as server


class ServerTest(TestCase):
    def test_supervisor_drains_invalid_http_before_next_request(self):
        from base64 import b64encode
        from http.client import BadStatusLine
        from carryform_native import Supervisor
        raw = (b64encode(b"bad header\r\n") + b"\n" + b64encode(b"extra") + b"\n.\n" +
               b64encode(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok") + b"\n.\n")
        host = Supervisor.__new__(Supervisor)
        host.process = Mock(stdin=BytesIO(), stdout=BytesIO(raw), poll=Mock(return_value=None))
        with self.assertRaises(BadStatusLine), host.request("/health"):
            self.fail("invalid status accepted")
        with host.request("/health") as response:
            self.assertEqual(response.read(), b"ok")
        self.assertEqual(host.process.stdout.read(), b"")

    @patch.dict("sys.modules", psutil=SimpleNamespace(Error=RuntimeError, NoSuchProcess=ProcessLookupError))
    def test_accelerator_tracks_peak_across_sandbox_descendants(self):
        backend = cpu.VllmBackend()
        backend.peak_rss = 0
        backend.process = Mock()
        worker = Mock()
        backend.process.children.return_value = [worker]
        backend.process.memory_info.return_value.rss = cpu.MIB
        worker.memory_info.side_effect = [SimpleNamespace(rss=r * cpu.MIB) for r in (180, 20)]
        backend._sample_rss()
        backend._sample_rss()
        backend.process.children.assert_called_with(recursive=True)
        self.assertEqual(cpu.peak_mib(backend), 181)
        backend.process.children.return_value = []
        self.assertRaises(RuntimeError, backend._sample_rss)

    @patch.dict("sys.modules", psutil=SimpleNamespace())
    def test_rejects_unsupported_backend_and_unpinned_bundle(self):
        with TemporaryDirectory() as tmp, patch.object(server, "Supervisor") as child:
            exe = Path(tmp)/"llama-server.exe"
            exe.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                server.verify_binary(exe)
            settings = cpu.plan("olmo2-1b-q4",8192,2,device="cpu")
            for device in ("cuda","metal"):
                with self.assertRaisesRegex(ValueError,"device"):
                    cpu.Engine(exe,dict(settings,device=device))
            child.assert_not_called()

    def test_stream_limits(self):
        for data in (b"data: {}\n",b": ping\ndata: {}\n\ndata: [DONE]\n"):
            self.assertEqual(list(server.events(BytesIO(data))),[{}])
        for data in (b'{"error":1}\n',b'data: {"error":true}\n',b'data: {}',b'data: '+b' '*(512<<10)+b'\n'):
            with self.assertRaises(RuntimeError):
                list(server.events(BytesIO(data)))

    def test_worker_reaped_on_readiness_disagreement(self):
        key = "olmo2-1b-q4"
        plan = cpu.plan(key,8192,2,device="cpu",context=1024)
        header = dict(layers=16,kv_heads=16,head_dim=128,value_dim=128,kv_head_sum=256,template_hash="present")
        engine = cpu.Engine()
        child = Mock()
        process = Mock()
        child.process.poll.return_value = None
        child.pid = 12345
        with patch.object(server,"Supervisor",return_value=child) as start, patch.object(cpu,"verify"), \
                patch.object(server,"verify_binary"), patch.object(server.carryform_gguf,"inspect",return_value=header), \
                patch.dict("sys.modules", psutil=SimpleNamespace(Process=process)), patch.object(engine,"_json") as read:
            read.side_effect = [{"status":"ok"}, {}, {"build_info":"other-build"}]
            with self.assertRaisesRegex(RuntimeError, "readiness"):
                engine.load(Path(__file__),cpu.TARGETS[key].sha256,plan)
            child.close.assert_called_once()
            self.assertIsNone(engine.child)
            self.assertIsNone(engine.key)
            config, token, memory = start.call_args.args
            self.assertEqual(len(token),64)
            self.assertNotIn(token, str(config))
            self.assertEqual(config["sha256"],cpu.TARGETS[key].sha256)
            self.assertFalse(config["persistent"])

    def test_audit_and_variable_citations(self):
        import carryform_tool as tool
        engine = cpu.Engine()
        engine.context,engine.max_output_tokens = 2048,128
        engine.speculative_mode,engine.alias = "none","one"
        def frames(payload):
            self.assertFalse(payload["cache_prompt"])
            self.assertNotIn("grammar",payload)
            yield dict(content="{}",tokens_predicted=1)
            yield dict(content="",tokens_predicted=2,stop=True,stop_type="eos",model="one")
        engine._stream = Mock(side_effect=frames)
        task = dict(tool=tool.incident()[1],cite="recovery")
        for lines in range(1,6):
            schema = tool.output_schema(task, "line\n"*lines)
            engine.generate([1],grammar_spec=schema,deterministic_audit=True,speculative_mode="ngram-simple")
            self.assertEqual(engine._stream.call_args.args[0]["json_schema"],schema)
        self.assertEqual(engine._stream.call_count,5)
        engine.speculative_mode = "ngram-simple"
        with self.assertRaises(ValueError):
            engine.generate([1],deterministic_audit=True)
        with self.assertRaises(ValueError):
            engine.save_kv_slot("one",Path("unapproved"))

    def test_compat_stream_requires_stop(self):
        engine = cpu.OpenAICompatEngine("http://127.0.0.1:7788", "test", {})
        chunks = [dict(choices=[dict(delta=dict(content="{}"))])]
        received = []
        with patch.object(engine,"_read",side_effect=lambda *args:iter(chunks)):
            with self.assertRaisesRegex(RuntimeError,"incomplete"):
                engine.generate([],{},on_token=lambda s,n:None)
            chunks.append(dict(choices=[dict(delta={},finish_reason="stop")]))
            result,_ = engine.generate([],{},on_token=lambda s,n:received.append(s))
            self.assertEqual(json.loads(result),{})
            self.assertEqual(received,["{}"])
