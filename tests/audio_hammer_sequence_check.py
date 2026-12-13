"""No-weight hammer soundtrack and exact AVI PCM fixture."""
import argparse
import json
import pathlib
import struct
import subprocess
import tempfile
import wave
import zlib
from audio_hammer_check import fixtures

ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_hammer_sequence.nex"
VISCO=ROOT/"tools/creator_hammer_visco.nex"

def chunk(tag,data):
    return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)

def png(i):
    raw=(b"\0"+bytes([60+i*40,90,120,255])*64)*64
    return (b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",64,64,8,6,0,0,0))+
            chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b""))

def chunks(data,start,end):
    while start<end:
        assert start+8<=end
        tag=data[start:start+4]; size=struct.unpack_from("<I",data,start+4)[0]
        body=start+8; stop=body+size
        assert stop<=end
        yield tag,body,stop
        start=stop+(size&1)
    assert start==end

def check_avi(path,pcm):
    data=path.read_bytes()
    assert data[:4]==b"RIFF" and data[8:12]==b"AVI "
    assert struct.unpack_from("<I",data,4)[0]+8==len(data)
    top=list(chunks(data,12,len(data)))
    movi=[(a,b) for t,a,b in top if t==b"LIST" and data[a:a+4]==b"movi"]
    assert len(movi)==1
    a,b=movi[0]; packets=list(chunks(data,a+4,b))
    assert [t for t,_,_ in packets]==[b"00dc",b"01wb"]*3
    assert all(z-x==3200 for t,x,z in packets if t==b"01wb")
    assert b"".join(data[x:z] for t,x,z in packets if t==b"01wb")==pcm

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",type=pathlib.Path); args=ap.parse_args()
    exe=args.nex.resolve(strict=True)
    base,_,_=fixtures(); base=dict(base)
    del base["steps"]
    job=dict(base,frames=3,fps=60,contact_damping_micro_Ns_m=500000,observation_q15=[[32767,0],[0,32767]])
    audio=dict(base,samples=2400,contact_damping_micro_Ns_m=500000,observation_q15=job["observation_q15"])
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(*args):
            return subprocess.run([str(exe),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        (d/"hammer-visco.json").write_text(json.dumps(audio))
        p=run("run",VISCO,0); assert p.returncode==0,p.stderr
        direct=(d/"hammer-visco.wav").read_bytes()
        path=d/"resonance.wav"
        for backend in ("run","interpret"):
            path.unlink(missing_ok=True); (d/"hammer-sequence.json").write_text(json.dumps(job))
            p=run(backend,TOOL,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-hammer-sequence/1",sample_rate=48000,samples_per_channel=2400,
                                  frames=3,fps=60,contact_damping_micro_Ns_m=500000)
            p=run(backend,TOOL,0); assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest and path.read_bytes()==direct
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                pcm=w.readframes(2400); assert len(pcm)==9600 and any(pcm)
            for i in range(3): (d/f"frame_{i:03}.png").write_bytes(png(i))
            avi=d/"sequence.avi"; avi.unlink(missing_ok=True)
            p=run("movie",".",60,3,avi.name); assert p.returncode==0,p.stderr
            check_avi(avi,pcm)
            for invalid in (dict(job,fps=59),dict(job,frames=1),dict(job,frames=120,fps=4)):
                path.unlink(missing_ok=True); (d/"hammer-sequence.json").write_text(json.dumps(invalid))
                p=run(backend,TOOL,0); assert p.returncode!=0 and not path.exists()
    print("PASS hammer sequence: exact 3-frame AVI PCM, 6 refusals, byte-identical WAV routes")

if __name__=="__main__": main()
