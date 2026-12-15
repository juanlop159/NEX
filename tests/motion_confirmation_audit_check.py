"""Host audit failure-path regression; mocked native execution, no quality claim."""
import json,pathlib,tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
import motion_confirmation_audit as a
from paired_promotion_audit import sha,canonical,split,model_identity

class AuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=pathlib.Path(self.tmp.name)
        self.exe=self.root/'nex';self.exe.write_bytes(b'runtime')
        self.meta=dict(id='audit',cfg=[11,5,2,2,7,2,3],merge_count=0,sizes=[1,1,1])
        self.model=self.root/'factorized-flow.json';self.fit=self.root/'motion-factorized-flow.json'
        self.model.write_bytes(canonical(dict(schema='nex-factorized-flow/1',encoder=self.meta,weights=[0])))
        self.fit.write_bytes(canonical(dict(schema='nex-factorized-flow/1',encoder=self.meta,weights=[1])))
        self.names=('token-training.json','token-heldout.json','token-calibration.json','token-confirmation.json')
        for i,name in enumerate(self.names):
            data=dict(schema='nex-token-clips/1',encoder=self.meta,clips=2,frames=3,width=2,height=2,
                      contexts=[[1,0,0,0]*3,[0,1,0,0]*3],rgb8=[i*4+1]*36+[i*4+2]*36)
            (self.root/name).write_bytes(canonical(data))
        cal=dict(schema='nex-paired-alignment-calibration/1',choice_q1000=250)
        raw=canonical(cal)
        self.m=dict(schema=a.SCHEMA,phase='calibration',route='run',
            executable_sha256=sha(self.exe.read_bytes()),source_sha256='source',timeout_seconds=180,
            calibration_seed=1,choice_q1000=250,report_utf8=raw.decode(),report_sha256=sha(raw),
            policy=[1,0,750,1000,500],
            models=dict(base=model_identity(self.model.read_bytes()),candidate=model_identity(self.fit.read_bytes())),
            splits={n:split((self.root/n).read_bytes()) for n in self.names[:3]})
        self.manifest=self.root/'manifest.json';self.output=self.root/'out.json'
        for key,value in [('source_id','source'),('motion_source_id','motion-source'),('test_timeout',180)]:
            p=patch.object(a,key,return_value=value);p.start();self.addCleanup(p.stop)
    def call(self,seed=2,digest=None):
        self.manifest.write_bytes(canonical(self.m))
        return a.confirm(self.exe,'run',self.root,self.fit,self.manifest,
                         digest or sha(self.manifest.read_bytes()),self.output,seed)
    def fake(self,cmd,cwd,**kw):
        self.assertEqual(set(p.name for p in cwd.iterdir()),
                         {'factorized-flow.json','motion-factorized-flow.json','token-confirmation.json'})
        self.assertEqual(cmd[-3:],['700','1250','250'])
        return SimpleNamespace(returncode=0,stderr=b'',stdout=canonical(
            dict(schema='nex-motion-confirmation/1',choice_q1000=250,flags=[0,1,1,1,1,1,1],eligible=0)))
    def test_write_once_and_isolation(self):
        with patch.object(a.subprocess,'run',side_effect=self.fake) as native:
            result=self.call();self.assertFalse(result['numerical_candidate_eligible'])
            self.assertEqual(result['motion_weights_q1000'],[700,1250])
            with self.assertRaises(ValueError):self.call()
            native.assert_called_once()
    def test_refuse_before_native(self):
        with patch.object(a.subprocess,'run') as native:
            with self.assertRaises(ValueError):self.call(seed=1)
            with self.assertRaises(ValueError):self.call(digest='0'*64)
            confirmation=self.root/self.names[3];original=confirmation.read_bytes()
            confirmation.write_bytes((self.root/self.names[0]).read_bytes())
            with self.assertRaises(ValueError):self.call()
            confirmation.write_bytes(original);self.fit.write_bytes(self.model.read_bytes())
            with self.assertRaises(ValueError):self.call()
            native.assert_not_called()
            self.assertFalse(self.output.exists())
if __name__=='__main__':unittest.main()
