"""Procedural scene test: independent raster oracle and source-gather visibility."""
import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
from nexvm_native import png_pixels

W,H=64,48

def frame(t):
    rgb=bytearray(); depth=[]; velocity=[]
    for y in range(H):
        for x in range(W):
            if y>=35:
                color=(55,65,77) if (x+2*y)%23<4 else (42,49,60)
            else:
                color=tuple(a+y//3 for a in (36,48,66))
                if 4<=x<=15 and 9<=y<35:
                    color=(116,100,74) if (x-5)%5==0 and y>=10 and (y-10)%8<3 else (27,38,52)
                if 47<=x<=59 and 13<=y<35: color=(31,41,55)
            u=x-24-t
            person=(u*u+(y-14)**2<=16 or (19<=y<=32 and -4<=u<=4)
                    or (22<=y<=29 and 4<=abs(u)<=7)
                    or (33<=y<=41 and min(abs(u-2),abs(u+2))<=1)
                    or (y==42 and -4<=u<=4))
            z=3; motion=(0,0)
            if person:
                color=(34,45,57) if u==0 and 19<=y<=32 else (19,26,36)
                z=2; motion=(0,1)
            sy=y-2*t+128; sx=x-t+128
            if (sx+3*(sy//7))%19==0 and sy%7<3:
                color=(142,170,199); z=1; motion=(2,1)
            rgb.extend(color); depth.append(z); velocity.append(motion)
    return bytes(rgb),depth,velocity

def expected():
    result=[]; frames=[frame(t) for t in range(8)]
    for before,after in zip(frames,frames[1:]):
        src,z,vel=before; dst,zd,_=after
        reused=holes=0
        for y in range(H):
            for x in range(W):
                q=y*W+x
                # Gather possible source pixels by the three known layer motions.
                hits=[]
                for layer,(dy,dx) in ((1,(2,1)),(2,(0,1)),(3,(0,0))):
                    sy,sx=y-dy,x-dx
                    if 0<=sy<H and 0<=sx<W:
                        p=sy*W+sx
                        if z[p]==layer and vel[p]==(dy,dx): hits.append((layer,p))
                if not hits: holes+=1; continue
                layer,p=min(hits)
                if layer==zd[q]:
                    assert src[3*p:3*p+3]==dst[3*q:3*q+3]
                    reused+=1
        assert 2300<reused<W*H and holes>0
        result.extend([reused,holes,W*H-reused])
    return frames,result

def main(command=None,artifacts=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    if command is None:
        p=argparse.ArgumentParser()
        p.add_argument("nex",type=pathlib.Path)
        p.add_argument("--artifacts",type=pathlib.Path)
        a=p.parse_args()
        variants=[(m,[str(a.nex.resolve()),m]) for m in ("run","interpret")]
        artifacts=a.artifacts
    else: variants=[("native",command)]
    frames,want=expected()
    src=pathlib.Path(__file__).with_name("rain_transport.nex").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp)
        for mode,prefix in variants:
            for t in range(8): (work/f"rain-{t}.png").unlink(missing_ok=True)
            r=subprocess.run(prefix+[str(src),"0"],cwd=work,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS procedural rain motion fixture"
            assert list(map(float,lines[:-1]))==want,(mode,lines,want)
            for t,(rgb,_,_) in enumerate(frames):
                assert png_pixels((work/f"rain-{t}.png").read_bytes())==(W,H,rgb),(mode,t)
        if artifacts is not None:
            artifacts.mkdir(parents=True,exist_ok=False)
            for t in range(8): shutil.copyfile(work/f"rain-{t}.png",artifacts/f"rain-{t}.png")
            report={"schema":"nex-procedural-rain/1","frames":8,"width":W,"height":H,"rgb_exact":True,
                    "transitions":[dict(zip(("reused","holes","fresh"),want[i:i+3])) for i in range(0,len(want),3)],
                    "scope":"procedural opaque layers; analytic target depth and fresh RGB; not neural synthesis, learned motion or perceptual evaluation"}
            (artifacts/"report.json").write_text(json.dumps(report,indent=2))
    print(f"PASS procedural rain: 8 exact PNGs, {sum(want[::3])} retained pixels over seven transitions")
if __name__=="__main__": main()
