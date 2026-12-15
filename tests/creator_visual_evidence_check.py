"""Failure-path coverage for visual evidence; no runtime or model downloads."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import creator_visual_evidence as v

class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out=Path(self.tmp.name)
        self.exe=self.out/"nex"
        self.exe.write_bytes(b"test runtime identity")
        self.calls=[]
        self.addCleanup(patch.stopall)
        patch.object(v,"check_image").start()

    def render(self, outcomes):
        def invoke(exe,work,route,source,args,timeout):
            self.calls.append((source,route,timeout))
            outcome=outcomes[(source,route)]
            if isinstance(outcome,Exception):
                raise outcome
            name="aurora.png" if source.endswith("aurora.nex") else "rain-study.png"
            (work/name).write_bytes(outcome)
            return None,0.01
        return patch.object(v,"invoke",side_effect=invoke)

    def test_timeout_preserves_single_route_and_continues(self):
        aurora="examples/aurora.nex"
        rain="examples/creator/rain-study.nex"
        outcomes={(aurora,"run"):b"aurora",
                  (aurora,"interpret"):subprocess.TimeoutExpired("nex",7),
                  (rain,"run"):b"rain",(rain,"interpret"):b"rain"}
        artifact={"file":"klein-synthetic.png"}
        with self.render(outcomes), patch.object(v,"synthetic",return_value=artifact) as synth:
            m=v.run_suite(self.exe,self.out,"revision",False,5,7)
        synth.assert_called_once()
        self.assertEqual(m["status"],"fail")
        self.assertEqual(m["budgets_seconds"],{"run":5,"interpret":7,"synthetic_route":180})
        self.assertEqual([c["status"] for c in m["cases"]],["fail","pass","pass"])
        self.assertEqual(m["cases"][0]["routes"][1]["status"],"timeout")
        self.assertEqual(m["cases"][0]["routes"][1]["budget_seconds"],7)
        self.assertEqual(m["cases"][0]["routes"][0]["artifact"]["verification"],"single-route")
        self.assertEqual((self.out/"aurora-run.png").read_bytes(),b"aurora")
        self.assertFalse((self.out/"aurora.png").exists())
        self.assertEqual((self.out/"rain-study.png").read_bytes(),b"rain")
        self.assertEqual([r["file"] for r in m["artifacts"]],["rain-study.png","klein-synthetic.png"])
        self.assertEqual(json.loads((self.out/"manifest.json").read_text()),m)
        self.assertEqual([x[2] for x in self.calls],[5,7,5,7])

    def test_mismatch_never_claims_parity(self):
        source="examples/aurora.nex"
        with self.render({(source,"run"):b"a",(source,"interpret"):b"b"}):
            c=v.procedural(self.exe,self.out,source,"aurora.png",800,500)
        self.assertEqual(c["status"],"fail")
        self.assertEqual(c["parity"]["status"],"fail")
        self.assertEqual([r["status"] for r in c["routes"]],["pass","pass"])
        self.assertFalse((self.out/"aurora.png").exists())

    def test_failed_run_does_not_skip_interpret(self):
        source="examples/aurora.nex"
        with self.render({(source,"run"):ValueError("render failed"),(source,"interpret"):b"b"}):
            c=v.procedural(self.exe,self.out,source,"aurora.png",800,500)
        self.assertEqual(c["status"],"fail")
        self.assertEqual([r["status"] for r in c["routes"]],["fail","pass"])
        self.assertTrue((self.out/"aurora-interpret.png").is_file())
        self.assertNotIn("artifact",c)

    def test_all_pass_and_explicit_procedural_scope(self):
        outcomes={(source,route):source.encode()
                  for source in ("examples/aurora.nex","examples/creator/rain-study.nex")
                  for route in ("run","interpret")}
        with self.render(outcomes), patch.object(v,"synthetic") as synth:
            m=v.run_suite(self.exe,self.out,"revision",True)
        synth.assert_not_called()
        self.assertEqual(m["status"],"pass")
        self.assertEqual(len(m["expected_cases"]),2)
        self.assertTrue(all(r["verification"]=="byte-identical" for r in m["artifacts"]))

    def test_interruption_keeps_incomplete_manifest(self):
        with patch.object(v,"procedural",side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                v.run_suite(self.exe,self.out,"revision",True)
        m=json.loads((self.out/"manifest.json").read_text())
        self.assertEqual(m["status"],"incomplete")
        self.assertEqual(len(m["expected_cases"]),2)
        self.assertEqual(m["cases"],[])

if __name__=="__main__":
    unittest.main()
