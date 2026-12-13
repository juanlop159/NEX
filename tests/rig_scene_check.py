"""Independent hierarchical poses and real semantic PNG animation."""
import argparse,copy,json,math,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def poses(job):
    out=[]
    for i in range(job["frames"]):
        t=i/max(1,job["frames"]-1);p={}
        for r in job["rig"]:
            x,y,z=[(r[k]+t*(r[k+3]-r[k]))/1000 for k in range(2,5)]
            a=(r[8]+t*(r[9]-r[8]))/1000
            if r[1]:
                px,py,pz,pa=p[r[1]]
                x,y,z=px+math.cos(pa)*x+math.sin(pa)*z,py+y,pz-math.sin(pa)*x+math.cos(pa)*z;a+=pa
            p[r[0]]=(x,y,z,a);out.extend(p[r[0]])
    return out
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    job=json.loads((ROOT/"examples/creator/rig-scene.json").read_text());want=poses(job)
    bad=[]
    for k in range(5):
        q=copy.deepcopy(job)
        if k==0:q["rig"][1][1]=3
        elif k==1:q["rig"][2][0]=2
        elif k==2:q["rig"][3][1]=4
        elif k==3:q["primitives"][1][1]=1
        else:q["rig"][1][9]=6285
        bad.append(q)
    names=[f"{p}_{i:03}.png" for i in range(job["frames"]) for p in ("frame","id","depth","normal","motion")]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];error=0.
        def run(b,t,j,*args):
            (d/"rig-scene.json").write_text(json.dumps(j))
            return subprocess.run([str(exe),b,str(ROOT/"tools"/t),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        for b in ("run","interpret"):
            p=run(b,"creator_rig_inspect.nex",job);assert p.returncode==0,p.stderr
            got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
            error=max(error,max(abs(a-b) for a,b in zip(got,want)));assert error<1e-12
            p=run(b,"creator_rig_scene.nex",job,-1);assert p.returncode==0 and not list(d.glob("*.png")),p.stderr
            p=run(b,"creator_rig_scene.nex",job,0);assert p.returncode==0,p.stderr
            assert sorted(x.name for x in d.glob("*.png"))==sorted(names)
            files=[(d/n).read_bytes() for n in names];assert len({files[i] for i in range(0,len(files),5)})==job["frames"]
            routes.append(files)
            for n in names:(d/n).unlink()
            for j in bad:
                p=run(b,"creator_rig_scene.nex",j,0);assert p.returncode!=0 and not list(d.glob("*.png"))
        assert routes[0]==routes[1]
    print(f"PASS rigid hierarchy: {2*len(want)} pose values, error {error:.17g}, {len(names)} identical PNGs, {2*len(bad)} refusals")
if __name__=="__main__":main()
