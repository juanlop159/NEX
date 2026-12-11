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
        # Original SD widths: 12,480 total channels across 16 blocks.
        for scale,pairs,bytes_ in ((0,16,16*2*12480),(1,16,16*4*12480),(7.5,32,16*6*12480)):
            r=run(dict(job,guidance=scale,kv_cache_bytes=67108864)); assert r.returncode==0,r.stderr
            m=json.loads(r.stdout); assert m["planned_kv_bytes"]==bytes_ and m["planned_kv_pairs"]==pairs and m["planned_avoided_kv_pairs"]==pairs
            assert m["kv_cache_budget_bytes"]==67108864
            assert not (d/"sd15.png").exists()
        r=run(dict(job,kv_cache_bytes=1)); assert r.returncode==0,r.stderr
        m=json.loads(r.stdout); assert m["planned_kv_bytes"]==m["planned_kv_pairs"]==m["planned_avoided_kv_pairs"]==0
        for bad in (dict(job,kv_cache_bytes=-1),dict(job,kv_cache_bytes=67108865),dict(job,kv_cache_bytes=1.5),dict(job,positive_ids=[]),dict(job,negative_ids=[49408]),dict(job,steps=1),dict(job,guidance=31),dict(job,seed=0),dict(job,positive_ids=[1]*78)):
            r=run(bad); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        r=run(job,1); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,r.stderr
        assert not (d/"sd15.png").exists()
    print("PASS Creator SD15 preflight: three guidance routes, four cache plans, ten refusals, no checkpoint access")
if __name__=="__main__": main()
