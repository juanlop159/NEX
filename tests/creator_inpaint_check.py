"""Hosted all-known adapter smoke; no checkpoint and no model download."""
import json,pathlib,subprocess,sys,tempfile
from creator_camera_check import rgba_png
from nexvm_native import png_pixels
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); rgb=bytes(i*37%256 for i in range(3072))
        rgba=bytes(v for i in range(1024) for v in (*rgb[3*i:3*i+3],255))
        (d/"reference.png").write_bytes(rgba_png(32,32,rgba))
        (d/"repair.png").write_bytes(rgba_png(32,32,bytes((0,0,0,255))*1024))
        def run(): return subprocess.run([str(exe),"run",str(ROOT/"tools/creator_inpaint.nex"),"17","4","2","0"],cwd=d,capture_output=True,text=True,timeout=300)
        r=run(); assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==dict(retained_pixels=1024,unet_calls=0)
        assert png_pixels((d/"completed.png").read_bytes())==(32,32,rgb)
        expected=bytes(rgb[(y//2*32+x//2)*3+c] for y in range(64) for x in range(64) for c in range(3))
        assert png_pixels((d/"completed_preview.png").read_bytes())==(64,64,expected)
        (d/"repair.png").write_bytes(rgba_png(32,32,bytes((1,1,1,255))*1024))
        assert run().returncode!=0
    print("PASS creator inpaint: exact all-known output, no checkpoint, nonbinary mask refusal")
if __name__=="__main__": main()
