"""Hosted explicit-token Creator preflight, no weights required."""
import json,pathlib,subprocess,sys,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    job=json.loads((ROOT/"examples/creator/sd15.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); path=d/"sd15.json"
        def run(j,mode=-1):
            path.write_text(json.dumps(j))
            return subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15.nex"),str(mode)],cwd=d,capture_output=True,text=True,timeout=300)
        for scale,calls in ((0,2),(1,2),(7.5,4)):
            r=run(dict(job,guidance=scale)); assert r.returncode==0,r.stderr
            assert json.loads(r.stdout)==dict(width=64,height=64,latent_side=8,unet_calls=calls)
            assert not (d/"sd15.png").exists()
        for bad in (dict(job,positive_ids=[]),dict(job,negative_ids=[49408]),dict(job,steps=1),dict(job,guidance=31),dict(job,seed=0),dict(job,positive_ids=[1]*78)):
            r=run(bad); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        r=run(job,1); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        assert not (d/"sd15.png").exists()
    print("PASS Creator SD15 preflight: three guidance routes, seven refusals, no checkpoint access")
if __name__=="__main__": main()
