"""Independent full-world Q8 Gaussian mixing reference, no model weights."""
import argparse
import json
import math
import pathlib
import subprocess
import tempfile
from fractions import Fraction
from sd15_camera_path import plan,reuse_sources,camera_manifest,verify_camera_manifest
from sd15_camera_path_check import gaussian,pixels,refused

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/camera_subpixel_probe.nex"
TOOL=ROOT/"tools/creator_sd15_transition.nex"

def reference(seed,side,p,frame):
    h,w=p["shape"]; my,mx=p["origin"]; y,x=p["coords"][frame]
    y-=256*my; x-=256*mx
    oy,fy=divmod(y,256); ox,fx=divmod(x,256)
    weights=[(256-fy)*(256-fx),(256-fy)*fx,fy*(256-fx),fy*fx]
    norm=math.sqrt(sum(v*v for v in weights))
    field=gaussian(seed,h*w*4)
    result=[]
    for iy in range(side):
        for ix in range(side):
            for c in range(4):
                value=0.
                for (dy,dx),v in zip(((0,0),(0,1),(1,0),(1,1)),weights):
                    if v:
                        index=((oy+iy+dy)*w+ox+ix+dx)*4+c
                        assert oy+iy+dy<h and ox+ix+dx<w
                        value+=v*field[index]
                result.append(value/norm)
    return result

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("exe",nargs="?",type=pathlib.Path)
    ap.add_argument("--nex",type=pathlib.Path)
    ap.add_argument("--module-only",action="store_true")
    a=ap.parse_args()
    assert a.exe is None or a.nex is None
    a.nex=a.nex or a.exe
    # Exact bounds for a negative fractional offset and positive fraction.
    keys=[[0,0,0],[1,-128,64],[2,-128,64],[3,256,-128],[4,0,0]]
    p=plan(8,5,keys,256)
    assert p["origin"]==(-1,-1) and p["shape"]==(10,10)
    job=dict(frames=5,camera_path_q8=keys,reuse_identical=2)
    assert reuse_sources(job)==[0,1,1,3,0]
    # At integral coordinates with the same world, direct samples agree.
    int_keys=[[0,0,0],[1,-2,1],[2,1,-1]]
    q8=[[f,y*256,x*256] for f,y,x in int_keys]
    for side in (8,16):
        integer=plan(side,3,int_keys)
        quantized=plan(side,3,q8,256)
        assert integer["shape"]==quantized["shape"]
        for i in range(3):
            assert reference(17,side,quantized,i)==pixels(17,side,integer,i)
    refused(lambda:plan(8,5,[[0,0,0],[4,2049,0]],256))
    refused(lambda:plan(8,5,[[0,0,0],[4,.5,0]],256))
    refused(lambda:plan(8,5,keys,16))
    refused(lambda:reuse_sources(dict(job,camera_path=[[0,0,0],[4,0,0]])))
    expected=camera_manifest(job,0)
    verify_camera_manifest(job,expected)
    for key,value in (("camera_source_frames",[0,1,1,3,1]),("camera_source_frames",[False,1,1,3,0]),
                      ("world_width",11),("crop_y_q8",255),("noise_mode","world-keyframes")):
        refused(lambda:verify_camera_manifest(job,dict(expected,**{key:value})))
    print("PASS Q8 host oracle: bounds, exact integer endpoints, return ledger, nine refusals",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    cases=(
        [[0,0,0],[1,128,128],[2,0,0]], # four equal weights
        [[0,0,0],[1,0,-64],[2,256,0]],  # x-only halo
        [[0,0,0],[1,-192,0],[2,0,256]], # y-only halo
        keys,                         # repeat and return
    )
    count=0; max_error=0.; values=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for side in (8,16):
            for path in cases:
                frames=path[-1][0]+1; p=plan(side,frames,path,256)
                fixture=dict(side=side,frames=frames,keys=path,seed=17,hold=-1,reuse=2)
                (d/"camera-fixture.json").write_text(json.dumps(fixture))
                j=dict(seed=17,end_seed=17,frames=frames,steps=2,guidance=1,latent_side=side,
                       positive_ids=[49406,3306,49407],negative_ids=[49406,49407],camera_path_q8=path,reuse_identical=2)
                (d/"sd15-transition.json").write_text(json.dumps(j))
                for backend in ("run","interpret"):
                    for i in range(frames):
                        cmd=[str(exe),backend,str(PROBE),str(i)] if a.module_only else [str(exe),backend,str(TOOL),"1",str(i)]
                        r=subprocess.run(cmd,cwd=d,capture_output=True,text=True,timeout=300)
                        assert r.returncode==0,(backend,r.stderr)
                        got=list(map(float,r.stdout.splitlines())); want=reference(17,side,p,i)
                        assert len(got)==len(want)
                        assert all(math.isclose(x,y,abs_tol=1e-12,rel_tol=1e-12) for x,y in zip(got,want))
                        max_error=max(max_error,max(abs(x-y) for x,y in zip(got,want)))
                        count+=1; values+=len(got)
                    if a.module_only:
                        r=subprocess.run([str(exe),backend,str(PROBE),"-1"],cwd=d,capture_output=True,text=True,timeout=60)
                        assert r.returncode==0,r.stderr
                        assert list(map(int,r.stdout.splitlines()))==reuse_sources(j)
                    else:
                        r=subprocess.run([str(exe),backend,str(TOOL),"-2","12"],cwd=d,capture_output=True,text=True,timeout=300)
                        assert r.returncode==0,r.stderr
                        m=json.loads(r.stdout)
                        verify_camera_manifest(j,m)
                        assert m["noise_mode"]=="world-keyframes-q8"
                        assert (m["world_height"],m["world_width"])==p["shape"]
                        assert (m["crop_y_q8"],m["crop_x_q8"])==tuple(-256*v for v in p["origin"])
                        n=sum(i==s for i,s in enumerate(reuse_sources(j)))
                        assert (m["evaluated_frames"],m["sequence_unet_calls"])==(n,n*2)
        assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
    print(f"PASS Q8 {'module' if a.module_only else 'transition'}: {count} crops, {values} independent values, max error {max_error:.17g}")
if __name__=="__main__": main()
