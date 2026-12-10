"""Bounded cache policy, immutable payload isolation and malformed inputs."""
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

def fixture():
    header={}; raw=bytearray()
    for name,values in (("a",[1,2,3,4]),("b",[5,6]),("c",[7,8]),("large",[1,2,3,4,5])):
        at=len(raw); raw.extend(struct.pack("<"+"f"*len(values),*values))
        header[name]=ent("F32",[len(values)],at,len(raw))
    at=len(raw); raw.extend(struct.pack("<I",0x7f800000))
    header["bad"]=ent("F32",[1],at,len(raw))
    return checkpoint(header,raw)

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_cache.nex").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"cache.safetensors"
        for mode,prefix in variants:
            def run(n):
                path.write_bytes(fixture())
                return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=120)
            r=run(0)
            assert r.returncode==0 and r.stdout.strip()=="PASS bounded immutable weight cache LRU",(mode,r.stdout,r.stderr)
            for n in range(1,10):
                r=run(n)
                diag="assert" if n<=3 else "weights: invalid or unsupported safetensors"
                assert r.returncode==1 and not r.stdout and diag in r.stderr,(mode,n,r.stdout,r.stderr)
    print("PASS weight cache: exact LRU counters, bypass, clear, independent decoded results, 31 exact subrange plans, nine refusals")

if __name__=="__main__": main()
