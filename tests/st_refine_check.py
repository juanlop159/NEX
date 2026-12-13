"""Verify loaded sequence refinement, temporal metrics and exact mask preservation."""
import argparse,json,math,pathlib,subprocess,tempfile
from film_test_io import read,write,gray
from st_oracle import predict
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);side=8;n=side*side
        def call(b,t,*a):return subprocess.run([str(exe),b,str(ROOT/"tools"/t),*map(str,a)],cwd=d,capture_output=True,text=True,timeout=180)
        names=[f"frame_{i:03}.png" for i in range(3)]
        def clear():
            for name in names:(d/name).unlink(missing_ok=True)
        p=call("run","creator_st_train.nex",-1,17,256);assert p.returncode==0 and not (d/"st-weights.json").exists()
        p=call("run","creator_st_train.nex",0,17,256);assert p.returncode==0,p.stderr
        checkpoint=(d/"st-weights.json").read_bytes();rows=json.loads(checkpoint)["weights"];w=rows[0]+rows[1]
        p=call("run","creator_st_demo.nex",side);assert p.returncode==0,p.stderr
        noisy=b"".join(read(d/f"noisy_{i:03}.png",side,side) for i in range(3))
        target=b"".join(read(d/f"target_{i:03}.png",side,side) for i in range(3))
        want=bytearray(len(noisy))
        for c in range(3):
            y=predict((3,side,side),[v/255 for v in noisy[c::3]],w)
            want[c::3]=bytes(math.floor(255*max(0,min(1,v))+.5) for v in y)
        masks=[int((i+f)%3==0) for f in range(3) for i in range(n)]
        for f in range(3):write(d/f"repair_{f:03}.png",side,side,gray([255*x for x in masks[f*n:(f+1)*n]]))
        expected=bytes(v if masks[i//3] else noisy[i] for i,v in enumerate(want))
        routes=[]
        for b in ("run","interpret"):
            clear();p=call(b,"creator_st_refine.nex",-1,3,side,side,1000);assert p.returncode==0 and not any((d/k).exists() for k in names)
            p=call(b,"creator_st_refine.nex",0,3,side,side,1000);assert p.returncode==0,p.stderr
            full=[(d/k).read_bytes() for k in names]
            got=b"".join(read(d/k,side,side) for k in names);assert got==want
            p=call(b,"creator_st_metrics.nex",3,side,side);assert p.returncode==0,p.stderr
            vals=list(map(float,p.stdout.splitlines()));assert len(vals)==4
            def metrics(a):
                e=[(x-y)/255 for x,y in zip(a,target)];step=3*n
                return math.fsum(x*x for x in e)/len(e),math.fsum((x-y)**2 for x,y in zip(e[step:],e))/ (len(e)-step)
            a,at=metrics(noisy);v,vt=metrics(got)
            assert all(abs(x-y)<1e-12 for x,y in zip(vals,(a,v,at,vt))) and v<a and vt<at
            clear();p=call(b,"creator_st_masked.nex",0,3,side,side,1000);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)["preserved_pixels"]==len(masks)-sum(masks)
            assert b"".join(read(d/k,side,side) for k in names)==expected
            masked=[(d/k).read_bytes() for k in names];routes.append((full,masked,vals))
            clear();p=call(b,"creator_st_refine.nex",0,3,side,side,0);assert p.returncode==0,p.stderr
            assert b"".join(read(d/k,side,side) for k in names)==noisy
            clear();write(d/"repair_000.png",side,side,gray([128]*n))
            p=call(b,"creator_st_masked.nex",0,3,side,side,1000);assert p.returncode!=0 and not any((d/k).exists() for k in names)
            write(d/"repair_000.png",side,side,gray([255*x for x in masks[:n]]))
            (d/"st-weights.json").write_text('{"schema":"nex-st-denoiser/1","weights":[]}')
            p=call(b,"creator_st_refine.nex",0,3,side,side,1000);assert p.returncode!=0 and not any((d/k).exists() for k in names)
            (d/"st-weights.json").write_bytes(checkpoint)
        assert routes[0]==routes[1]
        print(f"PASS refinement: {len(masks)-sum(masks)} exact retained pixels, six identical PNGs across routes, RGB/temporal metrics {routes[0][2]}")
if __name__=="__main__":main()
