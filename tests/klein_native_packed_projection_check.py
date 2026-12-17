"""Actual native output projection with independently written BF16 files."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def write(path,shape,values):
    raw=b"".join(struct.pack("<H",struct.unpack("<I",struct.pack("<f",v))[0]>>16) for v in values)
    head=json.dumps({"weight":{"dtype":"BF16","shape":shape,"data_offsets":[0,len(raw)]}},separators=(",",":")).encode()
    head+=b" "*(-len(head)%8)
    path.write_bytes(struct.pack("<Q",len(head))+head+raw)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path)
    p.add_argument("--route",choices=("run","interpret"));p.add_argument("--cpu-gemm",action="store_true");a=p.parse_args()
    exe=a.nex.resolve(strict=True);entry=ROOT/"tools/creator_klein_packed_projection_check.nex"
    n,di,dout=5,9,7
    weights=[((i*7)%19-9)/16 for i in range(di*dout)]
    expected=[sum(((r*13+i)%17-8)/8*weights[o*di+i] for i in range(di)) for r in range(n) for o in range(dout)]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);original=work/"original.safetensors";packed=work/"packed.safetensors"
        write(original,[dout,di],weights)
        write(packed,[di,dout],[weights[o*di+i] for i in range(di) for o in range(dout)])
        frozen=(original.read_bytes(),packed.read_bytes())
        count=0
        for route in ((a.route,) if a.route else ("run","interpret")):
            for tile,panel in ((1,1),(2,3),(5,7)):
                outputs=[]
                for backend in ((0,2) if a.cpu_gemm else (0,)):
                    for mode in (0,1):
                        result=subprocess.run([str(exe),route,str(entry),str(tile),str(panel),str(mode),str(backend)],
                                              cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=120)
                        assert result.returncode==0,result.stderr
                        lines=result.stdout.decode().splitlines()
                        assert len(lines)==3 and lines[0]=="NEX-PACKED-PROJECTION/1" and lines[-1]=="END NEX-PACKED-PROJECTION/1"
                        got=[float(v) for v in lines[1][1:-1].split()]
                        assert got==expected,(route,tile,panel,mode,got,expected)
                        outputs.append(result.stdout);count+=len(got)
                assert all(row==outputs[0] for row in outputs) and (original.read_bytes(),packed.read_bytes())==frozen
            print(route,"PASS original/packed projection, exact independent dyadic oracle",flush=True)
        print("PASS",count,"component comparisons")
if __name__=="__main__":main()
