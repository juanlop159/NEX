"""Full BF16 fused feed-forward, with residual destination and packed down control."""
import argparse,hashlib,json,math,os,statistics,struct,subprocess,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def write(path,tensors):
    head={};payload=bytearray()
    for name,rows,cols,values in tensors:
        assert len(values)==rows*cols
        raw=b''.join(struct.pack('<H',struct.unpack('<I',struct.pack('<f',v))[0]>>16) for v in values)
        head[name]=dict(dtype='BF16',shape=[rows,cols],data_offsets=[len(payload),len(payload)+len(raw)])
        payload.extend(raw)
    header=json.dumps(head,separators=(',',':')).encode();header+=b' '*(-len(header)%8)
    path.write_bytes(struct.pack('<Q',len(header))+header+payload)

def weights(shape,root):
    n,d,h,tile,panel,ff=shape
    g=[((i*17)%37-18)/128 for i in range(h*d)]
    u=[((i*11)%23-11)/128 for i in range(h*d)]
    down=[((i*7)%29-14)/128 for i in range(d*h)]
    original=[v for r in range(d) for v in ([3.,-2.,1.]+down[r*h:(r+1)*h])]
    packed=[original[r*(h+3)+j] for j in range(h+3) for r in range(d)]
    write(root/'ff.safetensors',[('input',2*h+2,d,[4.]*(2*d)+g+u),('output',d,h+3,original)])
    write(root/'down-packed.safetensors',[('output',h+3,d,packed)])
    x=[((i*13)%31-15)/32 for i in range(n*d)]
    want=[((i*5)%19-9)/16 for i in range(n*d)]
    for r in range(n):
        a=x[r*d:(r+1)*d];hidden=[]
        for j in range(h):
            q=math.fsum(a[k]*g[j*d+k] for k in range(d));v=math.fsum(a[k]*u[j*d+k] for k in range(d))
            hidden.append(q/(1+math.exp(-q))*v)
        # The same logical window boundaries are part of the contract.
        for first in range(0,h,ff):
            end=min(h,first+ff)
            for o in range(d):want[r*d+o]+=math.fsum(hidden[j]*down[o*h+j] for j in range(first,end))
    return want

def run(exe,route,shape,root,backend,packed,want):
    start=time.perf_counter()
    p=subprocess.run([str(exe),route,str(ROOT/'tools/creator_ff_complete_check.nex'),*map(str,(*shape,backend,packed))],cwd=root,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=120)
    elapsed=time.perf_counter()-start
    assert p.returncode==0,p.stderr
    lines=p.stdout.decode().splitlines();assert len(lines)==3 and lines[0]=='NEX-FF-COMPLETE/1' and lines[-1]=='END NEX-FF-COMPLETE/1'
    got=[float(x) for x in lines[1][1:-1].split()];assert len(got)==len(want) and all(math.isfinite(x) for x in got)
    err=max(abs(x-y) for x,y in zip(got,want));assert err<=1e-10,(shape,backend,packed,err)
    return got,err,elapsed

def case(exe,route,shape,root,benchmark=False):
    want=weights(shape,root);frozen={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    modes=((0,0),(0,1),(2,0),(2,1)) if shape[1]<768 else ((2,0),(2,1))
    ref=None;worst=delta=0.;times={m:[] for m in modes}
    for i in range(3 if benchmark else 1):
        for mode in (modes if i%2==0 else tuple(reversed(modes))):
            got,err,t=run(exe,route,shape,root,*mode,want);times[mode].append(t);worst=max(worst,err)
            if ref is None:ref=got
            else:
                e=max(abs(x-y) for x,y in zip(got,ref));assert e<=1e-10;delta=max(delta,e)
    assert frozen=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    print(route,shape,'PASS',len(want)*sum(map(len,times.values())),'components; max error',worst,'route delta',delta,'wall seconds',times,flush=True)
    if benchmark:print('packed median speedup',statistics.median(times[(2,0)])/statistics.median(times[(2,1)]),flush=True)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--benchmark',action='store_true');a=p.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for route in ('run','interpret'):case(exe,route,(5,9,11,2,3,4),root)
        case(exe,'run',(17,768,257,16,32,64),root,a.benchmark)
if __name__=='__main__':main()
