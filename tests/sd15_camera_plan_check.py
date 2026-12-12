"""No-weight authoring planner gate, independent rational easing."""
import argparse
import json
import pathlib
import random
import subprocess
import tempfile
from sd15_camera_path import authoring_manifest,plan
from sd15_camera_path_check import refused

ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_camera_plan.nex"

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe",nargs="?",type=pathlib.Path)
    a=ap.parse_args()
    fixed=dict(side=8,frames=5,units=256,ease=1,hold=-1,reuse=2,
               keys=[[0,0,0],[4,0,1024]])
    m=authoring_manifest(fixed)
    assert [row[2] for row in m["frames"]]==[0,160,512,864,1024]
    assert [row[2] for row in authoring_manifest(dict(fixed,ease=0))["frames"]]==[0,256,512,768,1024]
    assert authoring_manifest(dict(fixed,hold=2))["evaluated_frames"]==1
    jobs=[fixed,dict(fixed,ease=0),dict(fixed,hold=2),dict(fixed,units=1,keys=[[0,0,0],[4,0,8]])]
    rng=random.Random(773)
    for _ in range(16):
        side=rng.choice((8,16)); units=rng.choice((1,256)); frames=rng.randint(2,120)
        anchors=sorted(rng.sample(range(1,frames-1),min(5,frames-2)))+[frames-1]
        keys=[[0,0,0]]+[[f,rng.randint(-side*units,side*units),rng.randint(-side*units,side*units)] for f in anchors]
        jobs.append(dict(side=side,frames=frames,units=units,ease=rng.randrange(2),
                         hold=rng.choice((-1,frames//2)),reuse=rng.randrange(3),keys=keys))
    invalid=[dict(fixed,ease=2),dict(fixed,units=2),dict(fixed,hold=5),
             dict(fixed,reuse=3),dict(fixed,keys=[[0,0,0],[3,0,0]])]
    curve=dict(fixed,keys=[[0,0,0],[1,0,128],[2,0,0],[3,0,128],[4,0,0]],
               guidance=7.5,steps=2,guidance_rescale_keys_q8=[[0,0],[1,128],[2,256],[3,128],[4,0]])
    cm=authoring_manifest(curve)
    assert [row[3:] for row in cm["frames"]]==[[0,0],[1,128],[2,256],[1,128],[0,0]]
    assert cm["sequence_unet_calls"]==12
    jobs.extend([curve,dict(curve,hold=0),dict(curve,reuse=1),dict(curve,guidance_rescale_ease=1)])
    invalid.extend([dict(curve,guidance=1),dict(curve,steps=1),dict(curve,guidance_rescale=0),
                    dict(curve,guidance_rescale_keys_q8=[[0,0],[4,257]])])
    for j in invalid: refused(lambda:authoring_manifest(j))
    for j in jobs:
        p=plan(j["side"],j["frames"],j["keys"],j["units"],j["ease"])
        assert all(p["coords"][f]==(y,x) for f,y,x in j["keys"])
        m=authoring_manifest(j)
        assert m["evaluated_frames"]+m["reused_frames"]==j["frames"]
    print("PASS camera authoring oracle: 24 plans, nine refusals",flush=True)
    if a.exe is None: return
    exe=a.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,j):
            (d/"camera-plan.json").write_text(json.dumps(j))
            return subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=60)
        for backend in ("run","interpret"):
            for j in jobs:
                r=run(backend,j)
                assert r.returncode==0,(backend,r.stderr)
                assert json.loads(r.stdout)==authoring_manifest(j)
            for j in invalid:
                r=run(backend,j)
                assert r.returncode!=0 and not r.stdout
        assert list(d.iterdir())==[d/"camera-plan.json"]
    print("PASS NEX camera authoring: 48 exact manifests, eighteen refusals; no model access")
if __name__=="__main__": main()
