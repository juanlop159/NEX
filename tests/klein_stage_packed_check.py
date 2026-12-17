"""Independent host control: sidecar identity and exact tiny transpose."""
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_stage_packed import augment,SIDECARS
from klein_stage_session import AssetSession

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def stamp(path):
    s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def unchanged(before):
    if any(stamp(p)!=s for p,s in before.items()):raise ValueError("asset changed")
def refuse(fn,*args):
    try:fn(*args)
    except (ValueError,OSError):return
    raise AssertionError("expected refusal")

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        src=root/"klein-transformer.safetensors"
        # Synthetic raw BF16 words, not a safetensors model.
        vals=[0x3f80,0x8000,0x0001,0xbf80,0x4000,0x3e80]
        src.write_bytes(struct.pack("<6H",*vals))
        want=struct.pack("<6H",*(vals[o*3+i] for i in range(3) for o in range(2)))
        a,b=(root/n for n in SIDECARS)
        a.write_bytes(want);b.write_bytes(want)
        paths={src.name:src};before={src:stamp(src)};report={"klein":{"sha256":sha(src)}}
        base=(paths,before,report);calls=[]
        def verify(mode,source,double,single):
            assert mode=="verify" and source==src and (double,single)==(a,b)
            calls.append(1)
            original=struct.unpack("<6H",source.read_bytes())
            rows=struct.unpack("<6H",double.read_bytes())
            for i in range(3):
                for o in range(2):
                    if rows[i*2+o]!=original[o*3+i]:raise ValueError("wrong transpose")
            if single.read_bytes()!=double.read_bytes():raise ValueError("sidecar mismatch")
            return dict(checkpoint=report["klein"],sidecars=[dict(verified=True,source_sha256=sha(source),sidecar_sha256=sha(p)) for p in (double,single)])
        def audit(directory,manifest,source):return augment(directory,base,verify,stamp,unchanged)
        session=AssetSession(root,b"fixture",src,audit,unchanged)
        for _ in range(6):
            pp,stamps,result=session.get()
            assert pp=={src.name:src,**dict(zip(SIDECARS,(a,b)))}
            assert len(stamps)==3 and result["packed"]["sidecars"][0]["sidecar_sha256"]==sha(a)
        assert session.audits==1 and len(calls)==1 and "packed" not in report
        a.write_bytes(b"\0"*12)
        refuse(session.get);refuse(augment,root,base,verify,stamp,unchanged)
        a.write_bytes(want)
        def bad(mode,source,double,single):
            proof=verify(mode,source,double,single)
            proof["sidecars"][1]["verified"]=False
            return proof
        refuse(augment,root,base,bad,stamp,unchanged)
        def wrong_source(mode,source,double,single):
            proof=verify(mode,source,double,single)
            proof["sidecars"][0]["source_sha256"]="0"*64
            return proof
        refuse(augment,root,base,wrong_source,stamp,unchanged)
        b.unlink();os.link(a,b)
        refuse(augment,root,base,verify,stamp,unchanged)
        b.unlink();refuse(augment,root,base,verify,stamp,unchanged)
        b.write_bytes(want)
        def mutate(mode,source,double,single):
            proof=verify(mode,source,double,single)
            double.write_bytes(b"\1"*12)
            return proof
        refuse(augment,root,base,mutate,stamp,unchanged)
    print("PASS packed stage asset binding, exact tiny transpose, one audit, tamper and alias refusal")
if __name__=="__main__":main()
