"""Hosted 2.5D job smoke test with independently encoded RGBA fixtures."""
import json,pathlib,struct,subprocess,sys,tempfile,wave,zlib
from nexvm_native import png_pixels
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools"/"creator_camera.nex"
def rgba_png(w,h,pixels):
    def chunk(tag,data): return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
    rows=b"".join(b"\0"+pixels[4*w*y:4*w*(y+1)] for y in range(h))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,6,0,0,0))+chunk(b"IDAT",zlib.compress(rows))+chunk(b"IEND",b"")
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); w=h=16
        bg=bytes([30,60,90,255])*256
        fg=bytes(v for y in range(h) for x in range(w) for v in (210,40,15,255 if 4<=x<12 and 4<=y<12 else 0))
        (d/"background.png").write_bytes(rgba_png(w,h,bg)); (d/"foreground.png").write_bytes(rgba_png(w,h,fg))
        job=dict(width=w,height=h,fps=12,frames=3,start=[0,0,1,0],finish=[.125,0,1,0],foreground=1,background_parallax=0,foreground_parallax=1,matte=[0,0,0])
        path=d/"camera.json"; path.write_text(json.dumps(job))
        def run(n): return subprocess.run([str(exe),"run",str(TOOL),str(n)],cwd=d,capture_output=True,text=True,timeout=300)
        r=run(-1); assert r.returncode==0,r.stderr
        assert json.loads(r.stdout)==dict(width=16,height=16,fps=12,frames=3,audio_rate=48000,camera="layered-2.5d")
        assert not (d/"preview.png").exists() and not list(d.glob("frame_*.png"))
        r=run(2); assert r.returncode==0,r.stderr
        preview=(d/"preview.png").read_bytes()
        r=run(0); assert r.returncode==0,r.stderr
        for f in range(3):
            expected=bytes(v for y in range(h) for x in range(w) for v in ((210,40,15) if 4+f<=x<12+f and 4<=y<12 else (30,60,90)))
            assert png_pixels((d/f"frame_{f:03}.png").read_bytes())==(w,h,expected)
        assert preview==(d/"frame_001.png").read_bytes()
        with wave.open(str(d/"resonance.wav"),"rb") as a:
            assert (a.getframerate(),a.getnchannels(),a.getnframes())==(48000,2,12000)
            assert a.readframes(12000)==bytes(48000)
        bad=dict(job,finish=[0,0,0,0]); path.write_text(json.dumps(bad))
        assert run(-1).returncode!=0
    print("PASS camera creator: exact three-frame foreground translation, preview and audio")
if __name__=="__main__": main()
