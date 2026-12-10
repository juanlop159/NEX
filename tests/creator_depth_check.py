"""Hosted depth job: independent integer translation, masks and tile telemetry."""
import json,pathlib,subprocess,sys,tempfile,wave
from creator_camera_check import rgba_png
from nexvm_native import png_pixels
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools"/"creator_depth.nex"
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); w=h=16
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        rgb=bytes(v for y in range(h) for x in range(w) for v in (x*11,y*13,90,255))
        (d/"reference.png").write_bytes(rgba_png(w,h,rgb)); (d/"depth.png").write_bytes(rgba_png(w,h,bytes([0,0,0,255])*256))
        job=dict(width=w,height=h,fps=12,frames=3,intrinsics=[8,8,7.5,7.5],end=[0,.25,0,0],depth_min=1,depth_max=1,min_mass=.5,depth_band=0,matte=[3,5,7],tile_height=4,tile_width=4,halo=1)
        path=d/"depth.json"; path.write_text(json.dumps(job))
        def run(n): return subprocess.run([str(exe),"run",str(TOOL),str(n)],cwd=d,capture_output=True,text=True,timeout=300)
        r=run(-1); assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==dict(width=16,height=16,fps=12,frames=3,camera="supplied-depth",mask="white-needs-repair")
        r=run(2); assert r.returncode==0,r.stderr
        preview=(d/"preview.png").read_bytes(); mask=(d/"repair.png").read_bytes()
        r=run(0); assert r.returncode==0,r.stderr
        assert list(map(int,r.stdout.split()))==[0,0,0,16,64,110,32,64,110]
        for f in range(3):
            expected=bytes(v for y in range(h) for x in range(w) for v in ((3,5,7) if x<f else ((x-f)*11,y*13,90)))
            missing=bytes(v for y in range(h) for x in range(w) for v in ((255,)*3 if x<f else (0,)*3))
            assert png_pixels((d/f"frame_{f:03}.png").read_bytes())==(w,h,expected)
            assert png_pixels((d/f"repair_{f:03}.png").read_bytes())==(w,h,missing)
        assert preview==(d/"frame_001.png").read_bytes() and mask==(d/"repair_001.png").read_bytes()
        with wave.open(str(d/"resonance.wav"),"rb") as a: assert a.getnframes()==12000
        # Constant RGB is the unique harmonic extension, including border holes.
        (d/"reference.png").write_bytes(rgba_png(w,h,bytes((42,70,91,255))*256))
        path.write_text(json.dumps(dict(job,harmonic_iterations=64,harmonic_tolerance=.000001)))
        r=run(0); assert r.returncode==0,r.stderr
        vals=list(map(float,r.stdout.split())); assert len(vals)==18
        for f in range(3):
            assert vals[f*6:f*6+6]==[16*f,64 if f else 0,110 if f else 0,1,0,0]
            assert png_pixels((d/f"frame_{f:03}.png").read_bytes())==(w,h,bytes((42,70,91))*256)
            missing=bytes(v for y in range(h) for x in range(w) for v in ((255,)*3 if x<f else (0,)*3))
            assert png_pixels((d/f"repair_{f:03}.png").read_bytes())==(w,h,missing)
        path.write_text(json.dumps(dict(job,harmonic_iterations=513))); assert run(-1).returncode!=0
        path.write_text(json.dumps(dict(job,min_mass=0))); assert run(-1).returncode!=0
    print("PASS depth creator: three exact frames, repair masks and halo telemetry")
if __name__=="__main__": main()
