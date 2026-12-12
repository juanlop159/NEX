"""No-weight curve, exact source scheduling and combined transition regression."""
import argparse
import json
import pathlib
import random
import subprocess
import tempfile
from sd15_guidance_curve import plan,schedule,strength_at,verify_manifest
from sd15_camera_path import reuse_sources,verify_camera_manifest

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/sd_guidance_curve_probe.nex"
TOOL=ROOT/"tools/creator_sd15_transition.nex"

def refuse(fn):
    try: fn()
    except (AssertionError,KeyError): return
    raise AssertionError("invalid curve evidence accepted")

def source_oracle(base,values,mode):
    seen={}
    out=[]
    for i,(crop,value) in enumerate(zip(base,values)):
        key=(crop,value)
        if mode==2: out.append(seen.setdefault(key,i))
        elif mode==1 and i and (base[i-1],values[i-1])==key: out.append(out[-1])
        else: out.append(i)
    return out

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",type=pathlib.Path,nargs="?")
    ap.add_argument("--probe-only",action="store_true")
    a=ap.parse_args()
    assert not a.probe_only or a.nex is not None
    assert plan(5,[[0,0],[4,256]])==[0,64,128,192,256]
    assert plan(5,[[0,256],[4,0]],1)==[256,216,128,40,0]
    assert plan(3,[[0,0],[2,1]])==[0,1,1]
    assert plan(3,[[0,1],[2,0]])==[1,0,0]
    rng=random.Random(763)
    for _ in range(128):
        frames=rng.randint(2,120)
        points=sorted(rng.sample(range(1,frames-1),min(5,frames-2)))
        keys=[[i,rng.randint(0,256)] for i in [0,*points,frames-1]]
        for ease in (0,1):
            v=plan(frames,keys,ease)
            assert len(v)==frames and all(0<=x<=256 for x in v)
            assert all(v[i]==x for i,x in keys)
            for (i,x),(j,y) in zip(keys,keys[1:]):
                assert all(min(x,y)<=z<=max(x,y) for z in v[i:j+1])
    job=dict(seed=17,end_seed=17,frames=5,steps=2,guidance=7.5,latent_side=8,
             camera_path_q8=[[0,0,0],[1,0,128],[2,0,0],[3,0,128],[4,0,0]],
             reuse_identical=2,positive_ids=[49406,3306,49407],negative_ids=[49406,49407],
             guidance_rescale_keys_q8=[[0,0],[1,128],[2,256],[3,128],[4,0]])
    assert reuse_sources(job)==[0,1,2,1,0]
    assert reuse_sources(dict(job,hold_frame=0,reuse_identical=1))==[0,1,2,3,4]
    assert reuse_sources(dict(job,hold_frame=0))==[0,1,2,1,0]
    assert strength_at(job,2)==1 and strength_at(job,3)==.5
    assert verify_manifest(job,dict(guidance_rescale_curve_q8=[0,128,256,128,0],guidance_rescale=.5),3)==.5
    bad_jobs=[dict(job,guidance=1),dict(job,guidance_rescale=0),
              dict(job,guidance_rescale_ease=True),dict(job,guidance_rescale_keys_q8=[[0,0],[3,1]]),
              dict(job,guidance_rescale_keys_q8=[[0,0],[4,257]]),
              dict(job,guidance_rescale_keys_q8=[[0,0],[4,True]]),
              dict(job,guidance_rescale_keys_q8=[[0,0],[0,1],[4,2]]),
              dict(job,guidance_rescale_keys_q8=[[1,0],[4,2]]),
              dict(job,guidance_rescale_keys_q8=[[0,0],[4,.5]])]
    for bad in bad_jobs: refuse(lambda:schedule(bad))
    for m in ({},dict(guidance_rescale_curve_q8=[0,128,256,128,0]),
              dict(guidance_rescale_curve_q8=[0,128,256,128,0],guidance_rescale=True),
              dict(guidance_rescale_curve_q8=[0,128,256,128,1],guidance_rescale=.5)):
        refuse(lambda:verify_manifest(job,m,3))
    print("PASS guidance host oracle: 256 randomized curves, 13 refusals, exact strength-aware source schedules",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    cases=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=300)
        for backend in ("run","interpret"):
            for keys in ([[0,0],[4,256]],[[0,256],[4,0]],job["guidance_rescale_keys_q8"]):
                for ease in (0,1):
                    for mode,base in ((1,[0,0,0,3,3]),(2,[0,1,0,1,0])):
                        j=dict(frames=5,keys=keys,ease=ease,reuse=mode,base=base)
                        (d/"guidance-curve.json").write_text(json.dumps(j))
                        p=run(backend,PROBE)
                        assert p.returncode==0,(backend,p.stderr)
                        values=plan(5,keys,ease)
                        assert list(map(json.loads,p.stdout.splitlines()))==[values,source_oracle(base,values,mode)]
                        cases+=1
            for j in (dict(frames=5,keys=[[0,0],[4,257]],ease=0,reuse=2,base=[0,1,0,1,0]),
                      dict(frames=5,keys=[[0,0],[4,256]],ease=0,reuse=2,base=[0,0,1,3,3])):
                (d/"guidance-curve.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode!=0 and not p.stdout
        print(f"PASS NEX guidance probe: {cases} exact curve/source pairs, 4 refusals",flush=True)
        if a.probe_only: return
        for backend in ("run","interpret"):
            for frame in range(5):
                (d/"sd15-transition.json").write_text(json.dumps(job))
                p=run(backend,TOOL,-1,frame); assert p.returncode==0,p.stderr
                m=json.loads(p.stdout); verify_camera_manifest(job,m,frame)
                assert m["camera_source_frames"]==[0,1,2,1,0]
                assert m["evaluated_frames"]==3 and m["sequence_unet_calls"]==12
            p=run(backend,TOOL,-2,12); assert p.returncode==0,p.stderr
            m=json.loads(p.stdout); verify_camera_manifest(job,m)
            assert m["clip_calls"]==2 and m["audio_samples_per_channel"]==20000
            for bad in bad_jobs[:2]+bad_jobs[3:5]:
                (d/"sd15-transition.json").write_text(json.dumps(bad))
                p=run(backend,TOOL,-1,0); assert p.returncode!=0 and not p.stdout
        assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
    print("PASS combined NEX transition: 12 manifests, 8 refusals, no checkpoint IO")
if __name__=="__main__": main()
