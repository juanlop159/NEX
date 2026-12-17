"""Reject invalid convolution operands at the enclosing validation boundary."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
ENTRY=ROOT/"tools/creator_flux2_prechecked_guard.nex"
MARKER=b"NEX-FLUX2-PRECHECKED-GUARD/1"

def checkpoint(path,dtype,weight):
    fmt={"F32":"f","F16":"e","BF16":"H"}[dtype]
    if dtype=="BF16":
        weight=[struct.unpack("<I",struct.pack("<f",v))[0]>>16 for v in weight]
    raw=struct.pack("<"+fmt*2,*weight)
    bias=struct.pack("<"+fmt,0)
    header={"probe.weight":{"dtype":dtype,"shape":[1,2,1,1],"data_offsets":[0,len(raw)]},
            "probe.bias":{"dtype":dtype,"shape":[1],"data_offsets":[len(raw),len(raw)+len(bias)]}}
    text=json.dumps(header,separators=(",",":")).encode()
    text+=b" "*(-len(text)%8)
    path.write_bytes(struct.pack("<Q",len(text))+text+raw+bias)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"conv-probe.safetensors"
        for route in ("run","interpret"):
            for dtype in ("F32","F16","BF16"):
                for mode,weight in ((0,[2,4]),(1,[2,4]),(2,[float("inf"),4]),
                                    (3,[2,4]),(4,[2,4]),(5,[2,4])):
                    checkpoint(path,dtype,weight);before=path.read_bytes()
                    q=subprocess.run([str(exe),route,str(ENTRY),str(mode)],cwd=tmp,
                        env=dict(os.environ,NEX_NO_UPDATE="1"),capture_output=True,timeout=180)
                    assert before==path.read_bytes()
                    if mode==0:
                        assert q.returncode==0,q.stderr
                        lines=q.stdout.strip().splitlines()
                        assert lines==[MARKER,b"[0]",b"END "+MARKER],lines
                    else:
                        assert q.returncode!=0 and MARKER not in q.stdout and b"UNEXPECTED ACCEPTANCE" not in q.stdout,(mode,q.stdout,q.stderr)
                    print(route,dtype,mode,"PASS",flush=True)
    print("PASS guarded dispatch, immutable checkpoint and invalid input refusals")
if __name__=="__main__":main()
