"""Independent convolution oracle, exact cache A/B and checkpoint preservation."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from flux2_vae_check import near,parse_rgb
from flux2_vae_oracle import conv

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1,2,3,1,2,1,3),(2,3,3,7,1,4,4,2),
       (3,5,4,5,3,4,4,2),(5,7,3,8,3,4,7,2),
       (4,9,7,4,3,4,11,4),(32,32,32,5,3,4,32,2))

def checkpoint(path,ci,co,k,rank):
    weight=[((i*17)%41-20)/32 for i in range(ci*co*k*k)]
    bias=[((i*7)%13-6)/32 for i in range(co)]
    raw=struct.pack("<"+"f"*(len(weight)+len(bias)),*(weight+bias))
    split=4*len(weight)
    shape=[co,ci] if rank==2 else [co,ci,k,k]
    header={"probe.weight":{"dtype":"F32","shape":shape,"data_offsets":[0,split]},
            "probe.bias":{"dtype":"F32","shape":[co],"data_offsets":[split,len(raw)]}}
    text=json.dumps(header,separators=(",",":")).encode()
    text+=b" "*(-len(text)%8)
    path.write_bytes(struct.pack("<Q",len(text))+text+raw)
    return weight,bias

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path);p.add_argument("--vision",action="store_true")
    p.add_argument("--case-index",type=int,choices=range(len(CASES)),help="isolate one zero-based case for diagnosis")
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    cases=CASES if a.case_index is None else (CASES[a.case_index],)
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp);path=work/"conv-probe.safetensors"
        for h,w,ci,co,k,rank,tile,panel in cases:
            weights,bias=checkpoint(path,ci,co,k,rank);frozen=path.read_bytes()
            x=[((i*13)%37-18)/16 for i in range(h*w*ci)]
            want=conv(x,h,w,ci,co,k,weights,bias);outputs={}
            for backend in ((0,1,2) if a.vision else (0,)):
                for route in ("run","interpret"):
                    proc=subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_patch_cache_check.nex"),
                                         *map(str,(h,w,ci,co,k,rank,tile,panel,backend))],
                        cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
                    y=parse_rgb(proc,"NEX-FLUX2-PATCH-CACHE/1")
                    error=near(y,want)
                    assert path.read_bytes()==frozen
                    outputs[backend,route]=y
                    print(h,w,ci,co,k,rank,tile,panel,backend,route,"max_abs_error",error,flush=True)
                assert outputs[backend,"run"]==outputs[backend,"interpret"]
    if a.case_index is not None:print("DIAGNOSTIC subset only",a.case_index)
    print("PASS exact cached/uncached convolution, independent spatial oracle and checkpoint preservation")

if __name__=="__main__":main()
