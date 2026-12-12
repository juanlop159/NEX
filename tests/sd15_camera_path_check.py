"""Independent camera path contract and optional actual NEX crop comparisons."""
import argparse
import json
import math
import pathlib
import random
import subprocess
import tempfile
from sd15_camera_path import plan,job_coords,evaluated_indices,reuse_sources,verify_camera_manifest,validate_motion_job

ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_sd15_transition.nex"

def gaussian(seed,count):
    out=[]
    for _ in range((count+1)//2):
        seed=seed*16807%2147483647; u=seed/2147483647
        seed=seed*16807%2147483647; v=seed/2147483647
        radius=math.sqrt(-2*math.log(u)); angle=2*math.pi*v
        out.extend((radius*math.cos(angle),radius*math.sin(angle)))
    return out[:count]

def pixels(seed,side,p,frame):
    h,w=p["shape"]; my,mx=p["origin"]; y,x=p["coords"][frame]
    field=gaussian(seed,h*w*4)
    y-=my; x-=mx
    return [field[((y+iy)*w+x+ix)*4+c] for iy in range(side) for ix in range(side) for c in range(4)]

def refused(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid camera plan accepted")

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe",nargs="?",type=pathlib.Path)
    ap.add_argument("--nex",type=pathlib.Path)
    ap.add_argument("--module-only",action="store_true",help="check exact camera module using an existing runtime")
    a=ap.parse_args()
    assert a.exe is None or a.nex is None
    a.nex=a.nex or a.exe
    legacy=0
    for frames in (2,3,4,5,16,120):
        for dy in range(-8,9):
            for dx in range(-8,9):
                p=plan(8,frames,[[0,0,0],[frames-1,dy,dx]])
                expected=[tuple((1 if d>=0 else -1)*((2*abs(d)*i+frames-1)//(2*(frames-1))) for d in (dy,dx)) for i in range(frames)]
                assert p["coords"]==expected and p["shape"]==(8+abs(dy),8+abs(dx))
                legacy+=1
    keys=[[0,0,0],[2,-3,1],[4,-3,1],[6,2,-2]]
    p=plan(8,7,keys)
    assert p==dict(coords=[(0,0),(-2,1),(-3,1),(-3,1),(-3,1),(0,-1),(2,-2)],origin=(-3,-2),shape=(13,11))
    job=dict(frames=7,camera_path=keys,reuse_identical=1)
    assert evaluated_indices(job)==[0,1,2,5,6]
    assert evaluated_indices(dict(job,hold_frame=2))==[0]
    assert job_coords(dict(job,hold_frame=2))==[(-3,1)]*7
    loop=[[0,0,0],[1,2,0],[2,0,0],[3,2,0],[4,0,0]]
    loop_job=dict(frames=5,camera_path=loop)
    assert reuse_sources(dict(loop_job,reuse_identical=0))==list(range(5))
    assert reuse_sources(dict(loop_job,reuse_identical=1))==list(range(5))
    assert reuse_sources(dict(loop_job,reuse_identical=2))==[0,1,0,1,0]
    assert reuse_sources(dict(loop_job,reuse_identical=2,hold_frame=1))==[0]*5
    refused(lambda:reuse_sources(dict(frames=3,pan=[0,1],reuse_identical=2)))
    valid_job=dict(loop_job,seed=17,end_seed=17,reuse_identical=2)
    assert validate_motion_job(valid_job)
    for bad in (dict(valid_job,end_seed=73),dict(valid_job,camera_ease=2),
                dict(valid_job,camera_ease=True),dict(valid_job,pan=[0,1])):
        refused(lambda:validate_motion_job(bad))
    rng=random.Random(1729)
    for _ in range(128):
        frames=rng.randint(2,120)
        interior=sorted(rng.sample(range(1,frames-1),min(6,frames-2)))
        keys2=[[0,0,0]]+[[f,rng.randint(-8,8),rng.randint(-8,8)] for f in [*interior,frames-1]]
        p2=plan(8,frames,keys2)
        assert all(p2["coords"][f]==(y,x) for f,y,x in keys2)
        assert all(8<=v<=24 for v in p2["shape"])
        assert all(0<=y-p2["origin"][0]<=p2["shape"][0]-8 and 0<=x-p2["origin"][1]<=p2["shape"][1]-8 for y,x in p2["coords"])
    for side,frames,bad in ((32,7,keys),(8,1,keys),(8,7,[]),(8,7,[[0,1,0],[6,0,0]]),
                            (8,7,[[0,0,0],[5,0,0]]),(8,7,[[0,0,0],[0,1,0],[6,0,0]]),
                            (8,7,[[0,0,0],[6,9,0]]),(8,7,[[0,0,0],[6,.5,0]]),
                            (8,7,[[0,0,0],[6,True,0]]),(8,7,[[0,0],[6,0,0]])):
        refused(lambda:plan(side,frames,bad))
    refused(lambda:job_coords(dict(job,pan=[0,0])))
    refused(lambda:job_coords(dict(job,hold_frame=7)))
    refused(lambda:evaluated_indices(dict(job,reuse_identical=True)))
    print(f"PASS camera path host oracle: {legacy} legacy paths, 128 random paths, 4 reuse ledgers, 18 refusals",flush=True)
    assert not a.module_only or a.nex is not None
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    actual_cases=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,mode,frame,j):
            (d/"sd15-transition.json").write_text(json.dumps(j))
            return subprocess.run([str(exe),backend,str(TOOL),str(mode),str(frame)],cwd=d,
                                  capture_output=True,text=True,timeout=300)
        if a.module_only:
            for side in (8,16):
                p=plan(side,7,keys)
                (d/"camera-fixture.json").write_text(json.dumps(dict(side=side,frames=7,seed=17,keys=keys)))
                for backend in ("run","interpret"):
                    for i in range(7):
                        result=subprocess.run([str(exe),backend,str(ROOT/"tests/camera_path_probe.nex"),str(i)],cwd=d,capture_output=True,text=True,timeout=60)
                        assert result.returncode==0,(backend,result.stderr)
                        got=list(map(float,result.stdout.splitlines())); want=pixels(17,side,p,i)
                        assert len(got)==len(want)
                        assert all(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12) for x,y in zip(got,want))
                        actual_cases+=1
            for backend in ("run","interpret"):
                for mode in (0,1,2):
                    for hold in (-1,1):
                        fixture=dict(side=8,frames=5,seed=17,keys=loop,reuse=mode,hold=hold)
                        (d/"camera-fixture.json").write_text(json.dumps(fixture))
                        result=subprocess.run([str(exe),backend,str(ROOT/"tests/camera_path_probe.nex"),"-1"],cwd=d,capture_output=True,text=True,timeout=60)
                        assert result.returncode==0,(backend,result.stderr)
                        j=dict(loop_job,reuse_identical=mode)
                        if hold>=0: j["hold_frame"]=hold
                        assert list(map(int,result.stdout.splitlines()))==reuse_sources(j)
            print(f"PASS focused camera module: {actual_cases} crops and 12 source ledgers; transition not exercised")
            return
        for side in (8,16):
            j=dict(seed=17,end_seed=17,frames=7,steps=2,guidance=1,latent_side=side,
                   positive_ids=[49406,3306,49407],negative_ids=[49406,49407],
                   camera_path=keys,reuse_identical=1)
            p=plan(side,7,keys)
            for backend in ("run","interpret"):
                for i in range(7):
                    result=run(backend,1,i,j)
                    assert result.returncode==0,(backend,result.stderr)
                    got=list(map(float,result.stdout.splitlines()))
                    want=pixels(17,side,p,i)
                    assert len(got)==len(want)==side*side*4
                    assert all(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12) for x,y in zip(got,want))
                    actual_cases+=1
                result=run(backend,-2,12,j)
                assert result.returncode==0,result.stderr
                m=json.loads(result.stdout)
                verify_camera_manifest(j,m)
                assert m["noise_mode"]=="world-keyframes" and m["camera_keys"]==4
                assert (m["world_height"],m["world_width"])==p["shape"]
                assert (m["crop_y"],m["crop_x"])==(3,2)
                assert (m["evaluated_frames"],m["reused_frames"],m["sequence_unet_calls"])==(5,2,10)
                for bad in (dict(j,pan=[0,0]),dict(j,end_seed=73),dict(j,camera_path=[[0,0,0],[5,0,0]]),dict(j,hold_frame=7)):
                    result=run(backend,-1,0,bad)
                    assert result.returncode!=0 and not result.stdout
        for backend in ("run","interpret"):
            loop_render=dict(j,latent_side=8,frames=5,camera_path=loop,reuse_identical=2,camera_ease=1)
            r=run(backend,-2,12,loop_render)
            assert r.returncode==0,r.stderr
            m=json.loads(r.stdout); verify_camera_manifest(loop_render,m)
            assert m["camera_source_frames"]==[0,1,0,1,0]
            assert (m["evaluated_frames"],m["reused_frames"],m["sequence_unet_calls"])==(2,3,4)
            r=run(backend,-2,12,dict(loop_render,hold_frame=1))
            assert r.returncode==0,r.stderr
            assert json.loads(r.stdout)["camera_source_frames"]==[0]*5
        assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
    print(f"PASS camera path NEX: {actual_cases} latent crops, eight batch manifests and sixteen refusals; no weights")
if __name__=="__main__": main()
