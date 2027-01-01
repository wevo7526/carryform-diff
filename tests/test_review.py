"""Invented local examples. No model, remote upstream or external account."""
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch

import carryform_cpu as cpu
import carryform_ingest as ingest
import carryform_trials as trials


class ReviewTests(unittest.TestCase):
    def test_tiers(self):
        report = dict(workload_id="w", recipe_id="p", target="synthetic", peak_mib=1)
        for tier, required in (("screening",86),("certification",437)):
            for n in (required-1, required):
                report["observations"] = [dict(group=i, elapsed_ms=1, failure=False, regression=False)
                                          for i in range(n)]
                result = trials.screen([(report,1)],None,None,2,2,tier=tier)
                trial = result["trials"][0]
                self.assertEqual(trial["required_clean_groups"],required)
                self.assertEqual(result["status"],"hold" if n<required else "development_only")
                self.assertIn(tier.upper(),trials.bounds_text(result,trial))
            self.assertRaises(ValueError,trials.screen,[(report,1)],.1,None,2,2,tier=tier)

    def test_token_boundaries(self):
        model = Mock()
        model.tokenize.return_value = [1]
        cpu._format_messages(model,"olmo","system","<|assistant|>")
        calls = [(c.args[0],c.kwargs["special"]) for c in model.tokenize.call_args_list]
        self.assertIn((b"<|assistant|>",False),calls)
        for role in ("system","user","assistant"):
            self.assertIn((f"<|{role}|>\n".encode(),True),calls)
        for template in ("gemma","mistral"):
            model.reset_mock()
            model.token_bos.return_value=0
            model.tokenize.side_effect=lambda content,**kw:list(content)
            prefix = cpu._format_messages(model,template,"rule","",prefix=True)
            actual = cpu._format_messages(model,template,"rule","task")
            self.assertEqual(prefix,actual[:len(prefix)])
            self.assertTrue(bytes(prefix).endswith(b"rule\n\n"))

    def test_stream_and_cap(self):
        secret = "ghp_"+"x"*30
        def chunk(i,part):
            fn = dict(arguments=part)
            if not i:
                fn["name"]="demo"
            call = dict(index=0,function=fn)
            choice=dict(delta=dict(tool_calls=[call]),index=0,finish_reason="tool_calls" if i else None)
            return ("data: "+json.dumps(dict(model="m",choices=[choice]))+"\n\n").encode()
        args = json.dumps({"note":secret})
        partial = chunk(0,args[:17])+chunk(1,args[17:])
        body = partial+b"data: [DONE]\n\n"
        self.assertRaises(ValueError,ingest.assembled_events,partial)
        for token in ("AKIA"+"A"*16,"AIza"+"A"*35,"github_pat_"+"a"*16,"eyJxyz.abc.def","sig=private"):
            self.assertNotIn(token,ingest.scrub_secrets(token))
        with TemporaryDirectory() as name, patch.object(ingest,"build_opener") as client:
            proxy=ingest.start_shadow_proxy(name,"http://127.0.0.1:1",port=0,retain_days=1)
            def run(limit, mime):
                response=BytesIO(body)
                response.status=200
                response.headers={"Content-Type":mime}
                client.return_value.open.return_value=response
                thread=Thread(target=proxy.handle_request,daemon=True)
                with patch.object(ingest,"MAX_RESPONSE",limit):
                    thread.start()
                    conn = HTTPConnection(*proxy.server_address,timeout=5)
                    try:
                        conn.request("POST","/v1/test",b"{}")
                        reply = conn.getresponse()
                        return reply.status,reply.read()
                    finally:
                        conn.close()
                        thread.join(5)
            log=Path(name)/"captured.jsonl"
            with proxy:
                self.assertEqual(run(8,"application/json")[0],502)
                self.assertEqual(run(8,"text/event-stream"),(200,b""))
                self.assertFalse(log.exists())
                self.assertEqual(run(len(body),"text/event-stream"),(200,body))
                saved=log.read_text(encoding="utf-8")
                self.assertNotIn(secret,saved)
                self.assertIn("[REDACTED_SECRET]",saved)
