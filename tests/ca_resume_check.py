"""Exact resumable Adam checkpoints and inference-only export; reject without overwrite."""
import argparse,json,pathlib,tempfile
from film_test_io import run
JOB=dict(seed=17,rate_q1000=20,clip_q1000=700,updates=8)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);state=d/'ca-state.json';weights=d/'ca-weights.json';job=d/'ca-train.json';routes=[]
        for b in ('run','interpret'):
            state.unlink(missing_ok=True);weights.unlink(missing_ok=True);job.write_text(json.dumps(JOB))
            p=run(exe,b,'creator_ca_resume.nex',d,-1,0);assert p.returncode==0 and not state.exists()
            p=run(exe,b,'creator_ca_resume.nex',d,0,0);assert p.returncode==0,p.stderr;first=state.read_bytes()
            p=run(exe,b,'creator_ca_resume.nex',d,-1,1);assert p.returncode==0 and state.read_bytes()==first
            p=run(exe,b,'creator_ca_resume.nex',d,0,1);assert p.returncode==0,p.stderr;split=state.read_bytes()
            job.write_text(json.dumps(dict(JOB,updates=16)));p=run(exe,b,'creator_ca_resume.nex',d,0,0);assert p.returncode==0,p.stderr
            assert state.read_bytes()==split and json.loads(split)['updates']==16
            p=run(exe,b,'creator_ca_export.nex',d,-1);assert p.returncode==0 and not weights.exists()
            p=run(exe,b,'creator_ca_export.nex',d,0);assert p.returncode==0,p.stderr;inference=weights.read_bytes()
            x=json.loads(inference);s=json.loads(split);assert x['weights']==s['weights'] and x['updates']==16 and x['seed']==17
            routes.append((split,inference))
            for invalid in (dict(JOB,seed=18),dict(JOB,updates=241),dict(JOB,clip_q1000=701),dict(JOB,rate_q1000=21)):
                job.write_text(json.dumps(invalid));p=run(exe,b,'creator_ca_resume.nex',d,0,1)
                assert p.returncode!=0 and state.read_bytes()==split
            job.write_text(json.dumps(JOB));broken=json.loads(split);broken['second'][0][0]=-1;state.write_text(json.dumps(broken));raw=state.read_bytes()
            p=run(exe,b,'creator_ca_resume.nex',d,0,1);assert p.returncode!=0 and state.read_bytes()==raw
            p=run(exe,b,'creator_ca_export.nex',d,0);assert p.returncode!=0 and weights.read_bytes()==inference
        assert routes[0]==routes[1]
    print('PASS Adam resume: split 8+8 vs uninterrupted 16, exact state and exported weights across routes, 12 no-overwrite refusals')
if __name__=='__main__':main()
