"""Verify history-depth passes and independent depth-guarded transport."""
import argparse,json,math,pathlib,shutil,subprocess,tempfile
from semantic_scene_check import rgb
ROOT=pathlib.Path(__file__).resolve().parents[1]
def oracle(previous,old,new,flow,depth,expect,w,h,tolerance):
    def z(a,i):return int.from_bytes(a[3*i:3*i+3],"big")
    out=bytearray(w*h*3);mask=bytearray([255])*(w*h*3);known=rejected=0
    for i in range(w*h):
        a=3*i;dx,dy,valid=flow[a:a+3]
        x=math.floor(i%w-(dx-128)/4+.5);y=math.floor(i//w-(dy-128)/4+.5)
        assert (z(expect,i)>0)==(valid==255)
        if valid==255 and new[a] and 0<=x<w and 0<=y<h and old[3*(y*w+x)]==new[a]:
            src=y*w+x
            if not z(depth,src) or abs(z(depth,src)-z(expect,i))>tolerance:
                rejected+=1;continue
            out[a:a+3]=previous[3*src:3*src+3];mask[a:a+3]=bytes(3);known+=1
    return bytes(out),bytes(mask),known,rejected
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    j=json.loads((ROOT/"examples/creator/mesh-studio.json").read_text());j.update(width=16,height=12,frames=2);j["objects"][1]+=[200,1500]
    w,h=j["width"],j["height"];names=[f"{p}_{i:03}.png" for i in range(2) for p in ("frame","id","depth","normal","motion","history")]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/"mesh.json").write_text(json.dumps(j));routes=[]
        def run(b,t,*args):return subprocess.run([str(exe),b,str(ROOT/"tools"/t),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        for b in ("run","interpret"):
            for p in d.glob("*.png"):p.unlink()
            p=run(b,"creator_mesh_history.nex",-1);assert p.returncode==0 and not list(d.glob("*.png")),p.stderr
            p=run(b,"creator_mesh_history.nex",0);assert p.returncode==0,p.stderr
            routes.append([(d/n).read_bytes() for n in names])
        assert routes[0]==routes[1];assert not any(rgb(d/"history_000.png",w,h))
        for a,b in [("frame_000.png","previous.png"),("id_000.png","previous-id.png"),("id_001.png","current-id.png"),("motion_001.png","motion.png"),("depth_000.png","previous-depth.png"),("history_001.png","history.png")]:
            shutil.copyfile(d/a,d/b)
        data=[rgb(d/n,w,h) for n in ("previous.png","previous-id.png","current-id.png","motion.png","previous-depth.png","history.png")]
        want=oracle(*data,w,h,100);assert want[2]>0 and want[3]>0
        outputs=[]
        for b in ("run","interpret"):
            for n in ("transported.png","repair.png"):(d/n).unlink(missing_ok=True)
            p=run(b,"creator_mesh_transport.nex",-1,100);assert p.returncode==0,p.stderr
            assert not (d/"transported.png").exists() and not (d/"repair.png").exists()
            p=run(b,"creator_mesh_transport.nex",0,100);assert p.returncode==0,p.stderr
            meta=json.loads(p.stdout);assert meta==dict(schema="nex-mesh-transport/1",known_pixels=want[2],repair_pixels=w*h-want[2],depth_rejected=want[3])
            assert rgb(d/"transported.png",w,h)==want[0] and rgb(d/"repair.png",w,h)==want[1]
            outputs.append([(d/n).read_bytes() for n in ("transported.png","repair.png")])
            for n in ("transported.png","repair.png"):(d/n).unlink()
            p=run(b,"creator_mesh_transport.nex",0,1001);assert p.returncode!=0 and not (d/"transported.png").exists()
        assert outputs[0]==outputs[1]
    print(f"PASS history transport: {want[2]} reused, {want[3]} depth rejections, {w*h-want[2]} repair, 14 exact PNGs, 2 invalid tolerance refusals")
if __name__=="__main__":main()
