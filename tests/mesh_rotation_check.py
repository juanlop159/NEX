"""Rotated mesh geometry/motion and legacy translation fallback."""
import argparse,copy,json,pathlib,subprocess,tempfile
from semantic_scene_check import rgb
from mesh_geometry_oracle import frame
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_mesh.nex"
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    j=json.loads((ROOT/"examples/creator/mesh-studio.json").read_text())
    j.update(width=24,height=16,frames=2)
    rotating=copy.deepcopy(j);rotating["objects"][1]+=[200,1500];rotating["objects"][2]+=[-300,500]
    want=[frame(rotating,i) for i in range(2)];w,h=j["width"],j["height"]
    names=[f"{p}_{i:03}.png" for i in range(2) for p in ("frame","id","depth","normal","motion")]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,job,mode=0):
            for p in d.glob("*.png"):p.unlink()
            (d/"mesh.json").write_text(json.dumps(job))
            return subprocess.run([str(exe),backend,str(TOOL),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
        results=[]
        for backend in ("run","interpret"):
            p=run(backend,rotating);assert p.returncode==0,p.stderr
            for i in range(2):
                for prefix,expected in zip(("id","depth","normal","motion"),want[i]):
                    actual=rgb(d/f"{prefix}_{i:03}.png",w,h);assert actual==expected,(backend,i,prefix,sum(a!=b for a,b in zip(actual,expected)))
            results.append([(d/name).read_bytes() for name in names])
            bad=copy.deepcopy(rotating);bad["objects"][1][-1]=6285
            p=run(backend,bad);assert p.returncode!=0 and not list(d.glob("*.png"))
        assert results[0]==results[1]
        p=run("run",j);assert p.returncode==0,p.stderr
        legacy=[(d/name).read_bytes() for name in names]
        zero=copy.deepcopy(j)
        for row in zero["objects"]:row.extend([0,0])
        p=run("run",zero);assert p.returncode==0,p.stderr
        assert [(d/name).read_bytes() for name in names]==legacy and legacy!=results[0]
    print("PASS rotation: 18432 exact geometry values, 10 route-identical PNGs, 2 refusals and exact zero-yaw fallback")
if __name__=="__main__":main()
