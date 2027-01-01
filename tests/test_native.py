"""Exercise the security and release contracts without installing ML runtimes."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import carryform_accelerated as acc
from carryform_device import final_text, structural_tag, verify_gpu
from carryform_incident import recovery, phrases
from carryform_slots import SlotStore, identity
from carryform_tool import incident, output_schema


class NativeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root/"source"
        self.dst = self.root/"target"
        self.src.write_bytes(b"a"*600000)
        self.src.chmod(0o600)

    def test_cache_binding_and_quota(self):
        slots = SlotStore(self.root,"2099-01-01",1,"release")
        slots.put("one",self.src)
        self.assertFalse(SlotStore(self.root,"2099-01-01",1,"other").get("one",self.dst))
        slots.put("two",self.src)
        self.assertFalse(slots.get("one",self.dst))
        self.assertTrue(slots.get("two",self.dst))
        self.assertEqual(self.src.read_bytes(),self.dst.read_bytes())
        self.assertRaises(ValueError,SlotStore,self.root,"2000-01-01",1,"expired")
        self.assertEqual(list(slots.root.glob("*.kv")),[])

    def test_corrupt_state_never_restored(self):
        slots = SlotStore(self.root,"2099-01-01",1,"release")
        slots.put("a",self.src)
        with slots.path("a").open("r+b") as f:
            f.seek(-1,2)
            f.write(b"z")
        self.assertRaises(ValueError,slots.get,"a",self.dst)
        self.assertFalse(self.dst.exists())
        self.src.write_bytes(b"0"*(1<<20))
        self.assertRaises(ValueError,slots.put,"a",self.src)

    def manifest(self, backend):
        weights = self.root/"weights"
        weights.mkdir(exist_ok=True)
        files = {}
        for name in ("config.json","tokenizer_config.json","model.safetensors"):
            item = weights/name
            item.write_bytes(b"{}")
            files[name] = acc.digest(item)
        return dict(format=acc.FORM,backend=backend,files=files,version="1.2.3",reasoning=False,decoder="xgrammar",decoder_version="1.2.3",
                    context=2048,device="metal" if backend=="mlx" else "cuda",speculative_mode="none",
                    precision="float16",kernel="metal" if backend=="mlx" else "dense",
                    kv_type="auto" if backend=="mlx" else "fp8")

    def profile(self, spec):
        path = self.root/"release.json"
        path.write_text(json.dumps(spec))
        return acc.profile(path,spec["backend"])

    def test_release_and_platform_pins(self):
        for name in ("mlx","vllm"):
            spec = self.manifest(name)
            settings = self.profile(spec)
            with patch.object(acc.sys, "platform", "win32"):
                self.assertRaises(ValueError,acc.engine,self.root/"release.json",settings)
            (self.root/"weights"/"config.json").write_text("changed")
            self.assertRaises(ValueError,self.profile,spec)
        self.assertRaises(ValueError,self.profile,dict(spec,endpoint="remote"))

    def test_turboquant_requires_exact_reviewed_pair(self):
        spec = self.manifest("vllm")
        spec["kv_type"] = "turboquant_k8v4"
        self.assertRaises(ValueError,self.profile,spec)
        pair = self.root/"comparison.json"
        for value in (0,1):
            pair.write_text(json.dumps(dict(baseline_kv="fp8",candidate_kv=spec["kv_type"],
                weights=identity(spec["files"]),approved={"one":{"field":1}},baseline={"one":{"field":1}},
                candidate={"one":{"field":value}},reviewer="dev",accepted=True)))
            spec["comparison_sha256"] = acc.digest(pair)
            if not value:
                self.assertRaises(ValueError,self.profile,spec)
            else:
                self.assertEqual(self.profile(spec)["kv_type"],spec["kv_type"])

    def test_actual_gpu_and_decoding(self):
        kernel = "CutlassNvFp4Linear"
        gpu = dict(device="cuda",kernels=[kernel],major=10)
        verify_gpu(gpu,"nvfp4",kernel)
        for changes in (dict(major=9),dict(kernels=[kernel,"Marlin"]),dict(kernels=[])):
            self.assertRaises(ValueError,verify_gpu,dict(gpu,**changes),"nvfp4",kernel)
        engine = acc.VllmBackend()
        engine.speculative_mode = "none"
        spec = self.manifest("vllm")
        self.assertRaises(ValueError,engine._check,dict(spec,device="cpu"),spec)
        self.assertEqual(structural_tag({})["format"]["triggers"],["<answer>"])
        self.assertEqual(final_text("private<answer>{}</answer>"),"{}")
        for value in ("{}", "<answer>1</answer>later", "<answer>{}<answer>1</answer>"):
            self.assertRaises(ValueError,final_text,value)

    def test_grounding_is_scoped_and_abstains_on_conflict(self):
        system,tool,*_ = incident()
        task = dict(system=system,tool=tool,cite="recovery")
        text = "Production is back online."
        self.assertEqual(output_schema(task,text)["properties"]["evidence"],{"const":[1]})
        self.assertIn("oneOf",output_schema(dict(task,system="A different task"),text))
        self.assertEqual(recovery(["Production still fails."]),("denied",1))
        self.assertEqual(recovery(["The staging environment passed."]),("unknown",None))
        self.assertIsNone(recovery([text,"Production remains offline."]))
        for line in ("Is production working again?", "Production has never recovered.",
                     "Production works again if the fix ships.", "Some users recovered."):
            self.assertIsNone(recovery([line]))
        self.assertEqual(phrases(["The job queue stalled for all customers."])["impact_scope"],
                         ("all customers",1))

    def test_purge_after_expiry_and_directory_collision(self):
        from carryform_slots import purge,exclusive
        from carryform_local import execute,arguments
        (self.root/"profile.json").write_text('{"retain_until":"2000-01-01"}')
        store = SlotStore(self.root,"2099-01-01",1,"release")
        store.put("one",self.src)
        with exclusive(store.root):
            self.assertRaises(OSError,purge,self.root)
        receipt, code = execute(arguments(["purge-kv",str(self.root)]))
        self.assertEqual((receipt["removed"],code),(1,0))
        (store.root/"other").write_text("unrelated")
        self.assertRaises(ValueError,purge,self.root)

    def test_mp_never_releases_an_unchecked_answer(self):
        engine = acc.VllmBackend()
        engine.audit = False
        engine.context,engine.max_output_tokens = 1024,100
        engine.speculative_mode,engine.release_key = "none","release"
        engine.mp = None
        frames = [dict(text="valid",tokens=1),dict(result="stop")]
        with patch.object(engine,"_exchange",side_effect=lambda *a,**k: iter(frames)):
            self.assertEqual(engine.generate([1])[0],"valid")
            engine.mp = dict(canaries=engine.receipt,disk_mib=0)
            self.assertRaises(ValueError,engine.generate,[2])
            self.assertEqual(engine.generate([1])[0],"valid")
            frames[0]["text"] = "changed"
            seen = []
            with self.assertRaisesRegex(RuntimeError,"full recomputation"):
                engine.generate([1],on_token=lambda *args:seen.append(args))
            self.assertEqual(seen,[])

    def test_native_fit_and_reopen(self):
        import carryform_local as local
        from unittest.mock import Mock
        root = self.root/"workflow"
        local.execute(local.arguments(["init",str(root)]))
        self.profile(self.manifest("mlx"))
        fake = Mock(runtime_version="mlx/1.2.3/1",tokens=Mock(return_value=[1,2]))
        with patch.object(acc,"engine",return_value=fake) as start, patch.object(local.cpu, "peak_mib", return_value=10):
            data,code = local.execute(local.arguments(["fit",str(root),"mlx",str(self.root/"release.json"),
                                                      "--backend","mlx","--kv-cache-mib","16"]))
            self.assertEqual((data["backend"],code),("mlx",0))
            auth = local.tool.authorize(root,"run")
            local.reopen(root,auth)
            self.assertEqual(start.call_args.args[1]["slot_store"]["mib"],16)
            local.reopen(root,auth,audit=True)
            self.assertTrue(start.call_args.args[1]["deterministic_audit"])
            self.assertNotIn("slot_store",start.call_args.args[1])
            self.assertRaises(ValueError,local.reopen,root,auth,gpu_layers_override=0)
