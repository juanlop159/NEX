"""Full synthetic flow trajectory, cache immutability and independent dense oracle."""
import argparse,json,os,subprocess,tempfile,time
from pathlib import Path
from modern_klein_velocity_check import fixture,checkpoint,oracle
from modern_klein_schedule_check import schedule
from modern_flow_check import near
from modern_flow_oracle import rows

ROOT=Path(__file__).resolve().parents[1]

def accounting(tokens,image_tokens,context_width,width,head_width,steps):
    assert min(tokens,image_tokens,context_width,width,head_width,steps)>=1
    projection=tokens*context_width*width
    return dict(reference_macs=steps*projection,reused_macs=projection,
                avoided_macs=(steps-1)*projection,
                cached_projection_bytes=8*tokens*width,
                cached_phase_bytes=8*(tokens+image_tokens)*head_width,
                raw_context_bytes=8*tokens*context_width)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path)
    p.add_argument("--route",choices=("run","interpret"));p.add_argument("--vision",action="store_true");p.add_argument("--cpu-gemm",action="store_true",help="exercise standard-runtime backend 2")
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    j,w,img,txt=fixture();g=j["geometry"];v,c,*_=g
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);asset=work/"klein-transformer.safetensors";raw=checkpoint(w,g);asset.write_bytes(raw)
        for route in ((a.route,) if a.route else ("run","interpret")):
            for backend in ((0,1,2) if a.vision and a.cpu_gemm else (0,1) if a.vision else (0,2) if a.cpu_gemm else (0,)):
                for steps,tile,panel,ff in ((1,1,3,4),(2,2,3,4),(4,3,7,5)):
                    obj=dict(j,opts=[3,2,tile,panel,ff,backend],
                             image=rows(img,min(tile,3)*v),context=rows(txt,min(tile,2)*c))
                    (work/"klein-velocity.json").write_text(json.dumps(obj,allow_nan=False))
                    start=time.monotonic()
                    result=subprocess.run([str(exe),route,str(ROOT/"tools/creator_klein_static_check.nex"),
                                           str(steps),str(backend)],cwd=work,capture_output=True,
                                          env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
                    assert result.returncode==0,result.stderr
                    lines=result.stdout.decode().strip().splitlines()
                    assert lines[0]=="NEX-KLEIN-STATIC/1" and lines[-1]=="END NEX-KLEIN-STATIC/1"
                    assert len(lines)==steps+2
                    x=img[:];ts=schedule(3,steps)
                    for i,line in enumerate(lines[1:-1]):
                        assert line.startswith("[") and line.endswith("]")
                        got=[float(z) for z in line[1:-1].replace(","," ").split()]
                        velocity=oracle(dict(obj,time=ts[i]),w,x,txt)
                        x=[u+(ts[i+1]-ts[i])*b for u,b in zip(x,velocity)]
                        near(got,x)
                    assert asset.read_bytes()==raw
                    print(route,backend,steps,"trajectory parity and cache immutability",time.monotonic()-start,flush=True)
    report=accounting(512,768,7680,3072,128,4)
    assert report["avoided_macs"]==36238786560
    assert report["cached_projection_bytes"]==12582912
    print("Logical accounting only",report)
    print("PASS static conditioning: scalar and selected backend, full synthetic Euler trajectory")

if __name__=="__main__":main()
