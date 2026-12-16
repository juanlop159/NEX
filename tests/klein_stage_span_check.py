"""Differential span reader, exhaustive exponent strata and bounded timing evidence."""
import argparse,io,math,os,random,statistics,struct,subprocess,tempfile,time
from pathlib import Path
from klein_staged_native_check import read_values,pipeline
from klein_stage_codec_check import VALUES
from klein_stage_codec import HEADER,MAGIC,stream_to_tensor

ROOT=Path(__file__).resolve().parents[1]
def invoke(exe,route,work,shape,tile,fast,trace,timeout=180):
    start=time.monotonic()
    p=subprocess.run([str(exe),route,str(ROOT/"tools/creator_klein_stage_span_io.nex"),
                      *map(str,(*shape,tile,fast,trace))],cwd=work,capture_output=True,
                     env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=timeout)
    return p,time.monotonic()-start

def values():
    rng=random.Random(7419);out=list(VALUES)
    # Sample every legal exponent through 1e100, both signs, edge mantissas.
    for exponent in range(1356):
        for fraction in (0,1,(1<<52)-1,rng.getrandbits(52)):
            for sign in (0,1):
                v=struct.unpack("<d",struct.pack("<Q",(sign<<63)|(exponent<<52)|fraction))[0]
                if math.isfinite(v) and abs(v)<=1e100:out.append(v)
    return out

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path)
    p.add_argument("--route",choices=("run","interpret"));p.add_argument("--vision",action="store_true")
    p.add_argument("--full-context",action="store_true",help="optional 512x7680 reader stress; up to 900 seconds per route")
    p.add_argument("--valid-prefix",action="store_true")
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    vals=values();n=32;d=(len(vals)+n-1)//n;vals+= [0.]*(n*d-len(vals));shape=(1,n,d,0)
    raw=HEADER.pack(MAGIC,*shape)+struct.pack("<"+"d"*len(vals),*vals)
    for route in ((a.route,) if a.route else ("run","interpret")):
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp);src=work/"stage-input.f64";src.write_bytes(raw)
            for tile in (1,7,32):
                outputs=[]
                for fast in (0,1):
                    q,_=invoke(exe,route,work,shape,tile,fast,1)
                    assert q.returncode==0,q.stderr
                    dest=work/"decoded.f64";stream_to_tensor(io.BytesIO(q.stdout),dest,shape)
                    got=read_values(dest,shape);dest.unlink()
                    assert all(x==y for x,y in zip(vals,got))
                    assert all(x==0 or struct.pack("<d",x)==struct.pack("<d",y) for x,y in zip(vals,got))
                    outputs.append(q.stdout)
                assert outputs[0]==outputs[1] and src.read_bytes()==raw
            for bad in (raw[:-1],b"BADMAGIC"+raw[8:],
                        raw[:24]+struct.pack("<d",float("inf"))+raw[32:],
                        raw[:24]+struct.pack("<d",float("nan"))+raw[32:],
                        raw[:24]+struct.pack("<d",1e101)+raw[32:]):
                src.write_bytes(bad)
                for fast in (0,1):
                    q,_=invoke(exe,route,work,shape,7,fast,0);assert q.returncode!=0
            # Positive, bounded values avoid cancellation/overflow in timing sum.
            shape=(1,32,256,0);v=[(i%1024)/1024 for i in range(8192)]
            src.write_bytes(HEADER.pack(MAGIC,*shape)+struct.pack("<"+"d"*len(v),*v))
            samples={0:[],1:[]}
            for fast in (0,1,1,0,0,1):
                q,elapsed=invoke(exe,route,work,shape,8,fast,0)
                assert q.returncode==0,q.stderr
                assert float(q.stdout)==sum(v)
                samples[fast].append(elapsed)
            print(route,"reference seconds",samples[0],"span seconds",samples[1],
                  "median ratio",statistics.median(samples[0])/statistics.median(samples[1]),flush=True)
            if a.full_context:
                full=(1,512,7680,0);count=512*7680
                block=struct.pack("<"+"d"*1024,*(i/1024 for i in range(1024)))
                with src.open("wb") as output:
                    output.write(HEADER.pack(MAGIC,*full))
                    for _ in range(count//1024):output.write(block)
                samples=[]
                for fast in (0,1):
                    q,elapsed=invoke(exe,route,work,full,32,fast,0,900)
                    assert q.returncode==0,q.stderr
                    assert float(q.stdout)==count*1023/2048
                    samples.append(elapsed)
                print(route,"full context reference/span seconds",samples,"ratio",samples[0]/samples[1],flush=True)
        for backend in ((0,1) if a.vision else (0,)):
            with tempfile.TemporaryDirectory() as tmp:
                pipeline(exe,Path(tmp),route,backend,fast=True,prefix=a.valid_prefix)
    print("PASS span reader: exact nonzero binary64 bits, refusal, tiled stage PNG identity")
if __name__=="__main__":main()
