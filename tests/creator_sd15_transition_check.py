"""Independent initial-noise/sequence contract, no checkpoints required."""
import json
import math
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
MOD = 2147483647

def gaussian(count, seed):
    out = []
    while len(out) < count:
        seed = seed * 16807 % MOD
        r = math.sqrt(-2 * math.log(seed / MOD))
        seed = seed * 16807 % MOD
        theta = 2 * math.pi * seed / MOD
        out.extend((r * math.cos(theta), r * math.sin(theta)))
    return out[:count]

def main():
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    exe = pathlib.Path(sys.argv[1]).resolve()
    job = json.loads((ROOT / "examples/creator/sd15.json").read_text())
    job.update(end_seed=73, frames=5)
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        def run(mode, frame, j=job):
            (d / "sd15-transition.json").write_text(json.dumps(j))
            return subprocess.run([str(exe), "run", str(ROOT / "tools/creator_sd15_transition.nex"),
                                   str(mode), str(frame)], cwd=d, capture_output=True, text=True, timeout=300)
        for side in (8, 16):
            j = dict(job, latent_side=side)
            a, b = gaussian(side * side * 4, job["seed"]), gaussian(side * side * 4, job["end_seed"])
            for frame in range(5):
                r = run(1, frame, j)
                assert r.returncode == 0, r.stderr
                v = list(map(float, r.stdout.splitlines()))
                t = frame / 4
                expected = [(x*(1-t)+y*t)/math.hypot(1-t,t) for x,y in zip(a,b)]
                assert len(v) == len(expected)
                assert max(abs(x-y) for x,y in zip(v,expected)) < 1e-10
                r = run(-1, frame, j)
                assert r.returncode == 0, r.stderr
                assert json.loads(r.stdout) == dict(width=side*8,height=side*8,frame=frame,frames=5,
                                                     unet_calls=2,sequence_unet_calls=10)
            for scale in (0, 7.5):
                r = run(-1, 2, dict(j,guidance=scale))
                assert r.returncode == 0, r.stderr
                calls = 2 if scale == 0 else 4
                assert json.loads(r.stdout)["sequence_unet_calls"] == 5*calls
        for mode,frame,j in ((-1,-1,job),(-1,5,job),(-1,.5,job),(2,0,job),
                              (-1,0,dict(job,frames=1)),(-1,0,dict(job,frames=121)),
                              (-1,0,dict(job,end_seed=job["seed"])),(-1,0,dict(job,end_seed=0)),
                              (-1,0,dict(job,latent_side=32)),(-1,0,dict(job,guidance=31))):
            r = run(mode, frame, j)
            assert r.returncode != 0 and not r.stdout, (r.stdout,r.stderr)
        # Batch preflight counts CLIP encodings once, not once per frame.
        for side in (8, 16):
            for scale in (0, 1, 7.5):
                for fps in (4, 12, 24, 60):
                    r = run(-2, fps, dict(job,latent_side=side,guidance=scale))
                    assert r.returncode == 0, r.stderr
                    contexts = 1 if scale in (0,1) else 2
                    assert json.loads(r.stdout) == dict(width=side*8,height=side*8,
                        frame=0,frames=5,unet_calls=2*contexts,sequence_unet_calls=10*contexts,
                        fps=fps,clip_calls=contexts,audio_samples_per_channel=5*48000//fps)
        for fps,j in ((0,job),(3,job),(61,job),(29,job),(12.5,job),(4,dict(job,frames=41))):
            r = run(-2,fps,j)
            assert r.returncode != 0 and not r.stdout, (r.stdout,r.stderr)
        # Invalid batch render must refuse before attempting model access.
        r = run(3,29)
        assert r.returncode != 0 and not r.stdout
        # Independent full-world oracle: NEX reads addressable row spans;
        # Python generates the whole virtual field and extracts each crop.
        for side in (8,16):
            for dy,dx in ((0,0),(2,-3),(-side,side),(0,1)):
                j=dict(job,latent_side=side,end_seed=job["seed"],pan=[dy,dx])
                world_w=side+abs(dx)
                world=gaussian((side+abs(dy))*world_w*4,job["seed"])
                previous=None
                for frame in range(5):
                    y=max(0,-dy)+(1 if dy>=0 else -1)*((2*abs(dy)*frame+4)//8)
                    x=max(0,-dx)+(1 if dx>=0 else -1)*((2*abs(dx)*frame+4)//8)
                    expected=[world[((y+row)*world_w+x+col)*4+ch]
                              for row in range(side) for col in range(side) for ch in range(4)]
                    r=run(1,frame,j); assert r.returncode==0,r.stderr
                    v=list(map(float,r.stdout.splitlines()))
                    assert len(v)==len(expected)
                    assert max(abs(a-b) for a,b in zip(v,expected))<1e-10
                    if previous is not None:
                        py,px,pv=previous
                        for row in range(max(y,py),min(y+side,py+side)):
                            for col in range(max(x,px),min(x+side,px+side)):
                                ia=((row-y)*side+col-x)*4
                                ib=((row-py)*side+col-px)*4
                                assert v[ia:ia+4]==pv[ib:ib+4]
                    previous=(y,x,v)
                r=run(-2,12,j); assert r.returncode==0,r.stderr
                m=json.loads(r.stdout)
                assert (m["noise_mode"],m["pan_dy"],m["pan_dx"])==("world-pan",dy,dx)
        for j in (dict(job,pan=[0,1]),dict(job,end_seed=job["seed"],pan=[1]),
                  dict(job,end_seed=job["seed"],pan=[0,.5]),dict(job,end_seed=job["seed"],pan=[9,0])):
            r=run(-1,0,j)
            assert r.returncode!=0 and not r.stdout,(r.stdout,r.stderr)
        # A matched stationary control retains the SAME world geometry.
        # In particular, pan=[0,0] is not an equivalent control for [0,2].
        for side in (8,16):
            for dy,dx in ((0,2),(-3,1),(0,0)):
                j=dict(job,latent_side=side,end_seed=job["seed"],pan=[dy,dx])
                for hold in (0,2,4):
                    anchor=run(1,hold,j); assert anchor.returncode==0,anchor.stderr
                    control=dict(j,hold_frame=hold,reuse_identical=1)
                    for frame in (0,2,4):
                        r=run(1,frame,control)
                        assert r.returncode==0 and r.stdout==anchor.stdout,(r.stderr,side,dy,dx,hold,frame)
                    r=run(-2,12,control); assert r.returncode==0,r.stderr
                    m=json.loads(r.stdout)
                    assert (m["hold_frame"],m["evaluated_frames"],m["reused_frames"],m["sequence_unet_calls"])==(hold,1,4,2)
                # Independently count runs of adjacent equal crop coordinates.
                coords=[(math.floor(abs(dy)*i/4+.5),math.floor(abs(dx)*i/4+.5)) for i in range(5)]
                evaluated=1+sum(a!=b for a,b in zip(coords,coords[1:]))
                for scale in (0,1,7.5):
                    r=run(-2,12,dict(j,reuse_identical=1,guidance=scale))
                    assert r.returncode==0,r.stderr
                    m=json.loads(r.stdout)
                    assert (m["evaluated_frames"],m["reused_frames"],m["sequence_unet_calls"])==(evaluated,5-evaluated,evaluated*(4 if scale==7.5 else 2))
                # Reuse is opt-in; the matched control can also evaluate every frame.
                r=run(-2,12,dict(j,hold_frame=0,reuse_identical=0))
                assert r.returncode==0,r.stderr
                m=json.loads(r.stdout)
                assert m["sequence_unet_calls"]==10 and "reused_frames" not in m
        pan=dict(job,end_seed=job["seed"],pan=[0,2])
        for j,frame in ((dict(job,hold_frame=0),0),(dict(job,reuse_identical=0),0),
                        (dict(pan,hold_frame=-1),0),(dict(pan,hold_frame=5),0),
                        (dict(pan,hold_frame=.5),0),(dict(pan,reuse_identical=2),0),
                        (dict(pan,hold_frame=0),-1),(dict(pan,hold_frame=0),5)):
            r=run(1,frame,j)
            assert r.returncode!=0 and not r.stdout,(r.stdout,r.stderr)
        # Exact full-cache payload from the 16 cross-attention widths.
        # The cached projection is independent of the latent and timestep.
        for side in (8,16):
            for scale in (0,1,7.5):
                j=dict(job,latent_side=side,guidance=scale,kv_cache_bytes=67108864,
                       kv_cache_policy=1,kv_across_frames=1)
                contexts=1 if scale in (0,1) else 2
                tokens=(len(j["negative_ids"]) if scale==0 else len(j["positive_ids"]))
                if contexts==2: tokens+=len(j["negative_ids"])
                for mode,frame in ((-1,0),(-2,12)):
                    r=run(mode,frame,j); assert r.returncode==0,r.stderr
                    m=json.loads(r.stdout)
                    assert m["planned_kv_bytes"]==199680*tokens
                    assert m["planned_kv_pairs"]==16*contexts
                    assert m["planned_extra_avoided_kv_pairs"]==64*contexts
                    assert m["sequence_unet_calls"]==10*contexts
                hold=dict(j,pan=[0,1],hold_frame=0,reuse_identical=1,end_seed=j["seed"])
                r=run(-2,12,hold); assert r.returncode==0,r.stderr
                m=json.loads(r.stdout)
                assert m["planned_extra_avoided_kv_pairs"]==0 and m["evaluated_frames"]==1
        for j in (dict(job,kv_across_frames=1),dict(job,kv_across_frames=2),
                  dict(job,kv_across_frames=.5,kv_cache_bytes=65536)):
            r=run(-2,12,j); assert r.returncode!=0 and not r.stdout
        for side in (8,16):
            for scale in (0,1,7.5):
                j=dict(job,latent_side=side,guidance=scale)
                for mode,frame in ((-1,0),(-2,12)):
                    base=run(mode,frame,j); opt=run(mode,frame,dict(j,linear_policy=1))
                    assert base.returncode==opt.returncode==0,(base.stderr,opt.stderr)
                    assert json.loads(opt.stdout)==dict(json.loads(base.stdout),linear_policy=1)
                    zero=run(mode,frame,dict(j,linear_policy=0))
                    assert zero.returncode==0 and zero.stdout==base.stdout
        for invalid in (-1,2,.5):
            r=run(-2,12,dict(job,linear_policy=invalid))
            assert r.returncode!=0 and not r.stdout
        for side in (8,16):
            for policy in (0,1):
                j=dict(job,latent_side=side,linear_policy=policy)
                base=run(-2,12,j); assert base.returncode==0,base.stderr
                for budget in (1,1048576,268435456):
                    r=run(-2,12,dict(j,weight_cache_bytes=budget))
                    assert r.returncode==0,r.stderr
                    assert json.loads(r.stdout)==dict(json.loads(base.stdout),weight_cache_bytes=budget)
                zero=run(-2,12,dict(j,weight_cache_bytes=0))
                assert zero.returncode==0 and zero.stdout==base.stdout
        for invalid in (-1,.5,268435457):
            r=run(-2,12,dict(job,weight_cache_bytes=invalid))
            assert r.returncode!=0 and not r.stdout
        # Rescale changes prediction math, never the noise or call plan.
        for side in (8,16):
            for mode,frame in ((-1,0),(-2,12)):
                j=dict(job,latent_side=side,guidance=7.5)
                base=run(mode,frame,j); assert base.returncode==0,base.stderr
                zero=run(mode,frame,dict(j,guidance_rescale=0))
                assert zero.returncode==0 and zero.stdout==base.stdout
                for strength in (.5,1):
                    opt=run(mode,frame,dict(j,guidance_rescale=strength))
                    assert opt.returncode==0,opt.stderr
                    assert json.loads(opt.stdout)==dict(json.loads(base.stdout),guidance_rescale=strength)
        for scale,strength in ((0,.5),(1,.5),(.5,.5),(7.5,-.1),(7.5,1.1)):
            for mode,frame in ((-1,0),(-2,12)):
                r=run(mode,frame,dict(job,guidance=scale,guidance_rescale=strength))
                assert r.returncode!=0 and not r.stdout
        assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
    print("PASS SD15 transition: 10 Gaussian bridges, 14 single and 24 batch preflights, 17 bridge/batch refusals, 40 world crops, 8 pan preflights, 4 pan refusals, 54 matched crops, 42 reuse/control manifests, 8 additional refusals, 18 cross-frame KV manifests, 3 KV refusals, 12 shared-backend/legacy manifest comparisons and 3 policy refusals, 16 weight-cache manifest checks and 3 cache refusals, 12 rescale comparisons and 10 rescale refusals; no weights accessed")

if __name__ == "__main__":
    main()
