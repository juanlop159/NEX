"""Exact geometry oracle, hosted PNG parity, antialiasing and invalid jobs."""
import argparse,copy,json,pathlib,subprocess,tempfile
from semantic_scene_check import rgb
from mesh_geometry_oracle import frame
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_mesh.nex"
PREFIX=("frame","id","depth","normal","motion")
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    job=json.loads((ROOT/"examples/creator/mesh-studio.json").read_text())
    job.update(width=24,height=16,frames=2)
    w,h=job["width"],job["height"];expected=[frame(job,i) for i in range(2)]
    names=[f"{p}_{i:03}.png" for i in range(2) for p in PREFIX]
    duplicate=copy.deepcopy(job);duplicate["objects"][1][0]=duplicate["objects"][0][0]
    degenerate=copy.deepcopy(job);degenerate["objects"][0][9]=[0,0,1]
    invalid_index=copy.deepcopy(job);invalid_index["objects"][0][9]=[0,1,99]
    invalid_material=copy.deepcopy(job);invalid_material["materials"][0][3]=0
    invalid=[duplicate,degenerate,invalid_index,invalid_material,dict(job,samples=2),dict(job,fps=59),dict(job,width=512,height=512,frames=120),dict(job,camera=[0]*10)]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[]
        def clear():
            for p in d.glob("*.png"):p.unlink()
        def run(backend,mode,j):
            (d/"mesh.json").write_text(json.dumps(j))
            return subprocess.run([str(exe),backend,str(TOOL),str(mode)],cwd=d,capture_output=True,text=True,timeout=180)
        for backend in ("run","interpret"):
            clear();p=run(backend,-1,job);assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout);assert manifest["schema"]=="nex-mesh-scene/1" and not list(d.glob("*.png"))
            p=run(backend,0,job);assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest and sorted(x.name for x in d.glob("*.png"))==sorted(names)
            for i in range(2):
                for prefix,want in zip(PREFIX[1:],expected[i]):
                    got=rgb(d/f"{prefix}_{i:03}.png",w,h)
                    assert got==want,(backend,i,prefix,sum(a!=b for a,b in zip(got,want)))
            routes.append([(d/name).read_bytes() for name in names])
            clear();p=run(backend,2,job);assert p.returncode==0,p.stderr
            assert [(d/f"{prefix}_001.png").read_bytes() for prefix in PREFIX]==routes[-1][5:]
            clear()
            for j in invalid:
                p=run(backend,0,j);assert p.returncode!=0 and not list(d.glob("*.png"))
        assert routes[0]==routes[1]
        small=dict(job,width=8,height=8,frames=1)
        small_names=[f"{p}_000.png" for p in PREFIX]
        for samples in (1,4):
            aa=dict(small,samples=samples,ao_radius_mm=1000 if samples==4 else 0)
            aa_routes=[]
            for backend in ("run","interpret"):
                clear();p=run(backend,0,aa);assert p.returncode==0,p.stderr
                aa_routes.append([(d/name).read_bytes() for name in small_names])
            assert aa_routes[0]==aa_routes[1]
            if samples==1:baseline=aa_routes[0]
            else:
                assert aa_routes[0][0]!=baseline[0]
                assert aa_routes[0][1:]==baseline[1:]
    print(f"PASS mesh: {2*2*w*h*4*3} geometry channel values, 20 route-identical PNGs, 16 invalid refusals")
if __name__=="__main__":main()
