"""Isolated secondary-light zero fallback, geometry preservation and PNG parity."""
import argparse,json,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    j=json.loads((ROOT/"examples/creator/mesh-studio.json").read_text());j.update(width=8,height=8,frames=1)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,tool,job,mode=0):
            for p in d.glob("*.png"):p.unlink()
            (d/"mesh.json").write_text(json.dumps(job))
            p=subprocess.run([str(exe),backend,str(ROOT/"tools"/tool),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
            return p,{x.name:x.read_bytes() for x in d.glob("*.png")}
        p,baseline=run("run","creator_mesh.nex",j);assert p.returncode==0,p.stderr
        outputs=[]
        for backend in ("run","interpret"):
            p,zero=run(backend,"creator_mesh_bounce.nex",dict(j,bounce_q1000=0));assert p.returncode==0,p.stderr
            assert zero==baseline
            p,pre=run(backend,"creator_mesh_bounce.nex",dict(j,bounce_q1000=500),-1);assert p.returncode==0 and not pre,p.stderr
            p,out=run(backend,"creator_mesh_bounce.nex",dict(j,bounce_q1000=500));assert p.returncode==0,p.stderr
            assert out["frame_000.png"]!=baseline["frame_000.png"]
            assert all(out[k]==v for k,v in baseline.items() if not k.startswith("frame"))
            outputs.append(out)
            p,bad=run(backend,"creator_mesh_bounce.nex",dict(j,bounce_q1000=1001));assert p.returncode!=0 and not bad
        assert outputs[0]==outputs[1]
    print("PASS secondary-light: zero fallback and enabled PNG equality, center passes unchanged, 2 refusals")
if __name__=="__main__":main()
