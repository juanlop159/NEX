"""End-to-end hosted creator job: manifest, preview, PNGs, PCM and AVI."""
import json
import pathlib
import subprocess
import sys
import tempfile
import wave
import struct

ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools"/"creator_render.nex"
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    edit={"w":32,"h":24,"fps":12,"scenes":[
        {"start":0,"dur":.25,"transition":{"kind":"fade","dur":1/12},"clips":[{"kind":"solid","color":"#804020"}]},
        {"start":1/6,"dur":.25,"clips":[{"kind":"solid","color":"#204080"}]}]}
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); path=d/"edit.json"; path.write_text(json.dumps(edit))
        def run(*args): return subprocess.run([str(exe),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=120)
        manifest=run("run",TOOL,-1,0)
        assert manifest.returncode==0,manifest.stderr
        assert json.loads(manifest.stdout)==dict(width=32,height=24,fps=12,frames=5,audio_rate=48000,format="avi-mjpeg-pcm")
        assert sorted(p.name for p in d.iterdir())==["edit.json"]
        for selector,audio in ((-2,0),(6,0),(0,2),(1.5,0)):
            r=run("run",TOOL,selector,audio)
            assert r.returncode!=0 and not list(d.glob("*.png")) and not list(d.glob("*.wav"))
        r=run("run",TOOL,3,0); assert r.returncode==0,r.stderr
        preview=(d/"preview.png").read_bytes()
        assert preview[:8]==b"\x89PNG\r\n\x1a\n" and struct.unpack(">II",preview[16:24])==(32,24)
        r=run("run",TOOL,0,0); assert r.returncode==0,r.stderr
        frames=sorted(d.glob("frame_*.png")); assert len(frames)==5
        assert frames[2].read_bytes()==preview
        assert frames[0].read_bytes()!=frames[-1].read_bytes()
        with wave.open(str(d/"resonance.wav"),"rb") as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,20000)
            assert w.readframes(20000)==bytes(80000)
        r=run("movie",".",12,5,"out.avi"); assert r.returncode==0,r.stderr
        data=(d/"out.avi").read_bytes()
        assert data[:4]==b"RIFF" and data[8:12]==b"AVI " and struct.unpack_from("<I",data,4)[0]==len(data)-8
        def chunks(start,end):
            while start<end:
                tag=data[start:start+4]; size=struct.unpack_from("<I",data,start+4)[0]
                body=start+8; assert body+size<=end
                yield tag,body,size
                start=body+size+(size%2)
            assert start==end
        movi=[(body,size) for tag,body,size in chunks(12,len(data)) if tag==b"LIST" and data[body:body+4]==b"movi"]
        assert len(movi)==1
        body,size=movi[0]; packets=list(chunks(body+4,body+size))
        assert [tag for tag,_,_ in packets]==[b"00dc",b"01wb"]*5
        assert all(size==16000 and data[body:body+size]==bytes(size) for tag,body,size in packets if tag==b"01wb")
        r=run("run",TOOL,0,1); assert r.returncode==0,r.stderr
        with wave.open(str(d/"resonance.wav"),"rb") as w:
            assert w.getnframes()==20000 and any(w.readframes(20000))
        bad=dict(edit,fps=29); path.write_text(json.dumps(bad))
        r=run("run",TOOL,-1,0); assert r.returncode!=0
    print("PASS creator: preflight, deterministic preview, 5 frames, synchronized PCM and AVI packet structure")
if __name__=="__main__": main()
