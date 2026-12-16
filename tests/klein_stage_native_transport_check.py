"""Standalone native binary64 transport: no checkpoint assets or ML packages."""
import argparse
import math
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
HEADER=struct.Struct("<8sIIII")
MAGIC=b"NEXF64L1"

def payload(shape,values):
    return HEADER.pack(MAGIC,*shape)+struct.pack("<"+"d"*len(values),*values)

def diagnostic_values():
    rng=random.Random(3271)
    out=[0.,-0.,5e-324,-5e-324,1e100,-1e100,1.,-1.]
    for exponent in range(0,1356,17):
        for fraction in (0,1,(1<<52)-1,rng.getrandbits(52)):
            for sign in (0,1):
                value=struct.unpack("<d",struct.pack("<Q",(sign<<63)|(exponent<<52)|fraction))[0]
                if math.isfinite(value) and abs(value)<=1e100:out.append(value)
    return out

def check(exe,route,work):
    entry=ROOT/"tools/creator_klein_stage_span_io.nex"
    path=work/"stage-input.f64"
    def call(shape,tile,fast,trace,ok=True):
        start=time.monotonic()
        proc=subprocess.run([str(exe),route,str(entry),*map(str,(*shape,tile,fast,trace))],
                            cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=120)
        elapsed=time.monotonic()-start
        if not ok:
            assert proc.returncode!=0
            return
        assert proc.returncode==0,proc.stderr
        return proc.stdout,elapsed
    vals=diagnostic_values();n=8;d=(len(vals)+n-1)//n
    vals += [0.]*(n*d-len(vals))
    exact=0
    for kind,step in ((1,0),(3,0),(2,1)):
        shape=(kind,n,d,step);raw=payload(shape,vals);path.write_bytes(raw)
        for tile in (1,3,8):
            logs=[]
            for fast in (0,1):
                stdout,_=call(shape,tile,fast,1)
                lines=stdout.decode().splitlines()
                assert lines[0]=="NEX-KLEIN-STAGE/1" and lines[-1]=="END NEX-KLEIN-STAGE/1"
                decoded=[float(v) for line in lines[1:-1] for v in line[1:-1].split()]
                assert len(decoded)==len(vals)
                for a,b in zip(vals,decoded):
                    assert a==b
                    if a!=0:assert struct.pack("<d",a)==struct.pack("<d",b)
                exact+=len(vals)
                logs.append(stdout)
            assert logs[0]==logs[1] and path.read_bytes()==raw
        wrong=(3 if kind==1 else 1,n,d,step)
        for fast in (0,1):call(wrong,3,fast,0,False)
    for wrong in (raw[:-1],raw[:24]+struct.pack("<d",float("inf"))+raw[32:],
                  raw[:24]+struct.pack("<d",float("nan"))+raw[32:],
                  raw[:24]+struct.pack("<d",1e101)+raw[32:]):
        path.write_bytes(wrong)
        for fast in (0,1):call(shape,3,fast,0,False)
    shape=(3,32,256,0);vals=[(i%1024)/1024 for i in range(8192)]
    path.write_bytes(payload(shape,vals));samples={0:[],1:[]}
    for fast in (0,1,1,0,0,1):
        stdout,elapsed=call(shape,8,fast,0)
        assert float(stdout)==sum(vals)
        samples[fast].append(elapsed)
    print(route,"exact decoded component comparisons",exact,"reference seconds",samples[0],
          "span seconds",samples[1],"median ratio",statistics.median(samples[0])/statistics.median(samples[1]),flush=True)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path)
    p.add_argument("--route",choices=("run","interpret"));a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    for route in ((a.route,) if a.route else ("run","interpret")):
        with tempfile.TemporaryDirectory() as tmp:check(exe,route,Path(tmp))
    print("PASS native context/latent/projected binary64 transport")

if __name__=="__main__":main()
