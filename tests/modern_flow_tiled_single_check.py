"""Ranged tiled single block versus independent dense scalar oracle.

The small BF16 checkpoint contains synthetic deterministic weights, not FLUX weights.
"""
import argparse,json,math,os,pathlib,random,struct,subprocess,tempfile
from modern_flow_oracle import rows,flat,linear,norm,qkv,attention,swiglu,gated
from modern_flow_check import near
ROOT=pathlib.Path(__file__).resolve().parents[1]

def fixture():
    rng=random.Random(873)
    n,heads,hd,hidden=7,2,8,13;d=heads*hd;width=3*d+2*hidden
    def weights(n):return [rng.randint(-8,8)/64 for _ in range(n)]
    def gains(n):return [1+rng.randint(-4,4)/32 for _ in range(n)]
    p=[weights(d*width),gains(hd),gains(hd),weights((d+hidden)*d)]
    x=[rng.uniform(-1,1) for _ in range(n*d)]
    mod=[rng.uniform(-.25,.25) for _ in range(3*d)]
    ids=[[0,0,0,i] for i in range(3)]+[[0,i//2,i%2,0] for i in range(4)]
    j=dict(schema="nex-modern-tiled-single/1",cfg=[n,heads,hd,hidden,3,4,5,0],
           ids=flat(ids),axes=[2,2,2,2],theta=2000,eps=1e-6,mod=mod)
    return j,p,x

def dense(j,p,x):
    n,heads,hd,h,*_=j["cfg"];d=heads*hd
    x=rows(x,d);mixed=linear(norm(x,j["mod"],j["eps"]),p[0],3*d+2*h)
    q=qkv([r[:3*d] for r in mixed],p[1],p[2],heads,hd,j["eps"])
    a=attention(*q,rows(j["ids"],len(j["axes"])),j["axes"],heads,hd,j["theta"])
    ff=swiglu([r[3*d:] for r in mixed])
    return flat(gated(x,linear([u+v for u,v in zip(a,ff)],p[3],d),j["mod"]))

def checkpoint(j,p):
    _,heads,hd,h,*_=j["cfg"];d=heads*hd;width=3*d+2*h
    def oi(w,di,co):return [w[i*co+o] for o in range(co) for i in range(di)]
    fields=[("linear1.weight",[width,d],oi(p[0],d,width)),
            ("q_norm.weight",[hd],p[1]),("k_norm.weight",[hd],p[2]),
            ("linear2.weight",[d,d+h],oi(p[3],d+h,d))]
    header={};payload=bytearray()
    for name,shape,vals in fields:
        first=len(payload)
        for v in vals:
            bits=struct.unpack("<I",struct.pack("<f",v))[0]
            assert bits&65535==0
            payload.extend(struct.pack("<H",bits>>16))
        header[name]=dict(dtype="BF16",shape=shape,data_offsets=[first,len(payload)])
    raw=json.dumps(header,separators=(",",":")).encode();raw+=b" "*(-len(raw)%8)
    return struct.pack("<Q",len(raw))+raw+payload,header,8+len(raw)

def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);ap.add_argument("--vision",action="store_true")
    ap.add_argument("--route",choices=("run","interpret"));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,p,x=fixture();n,heads,hd,h,*_=j["cfg"];d=heads*hd
    raw,header,offset=checkpoint(j,p);want=dense(j,p,x);maxerr=0.;results=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp);asset=work/"modern-tiled.safetensors";asset.write_bytes(raw);job=work/"modern-tiled.json"
        def call(route,obj,vec,backend,ok=True):
            tile=obj["cfg"][4];data=dict(obj,tiles=rows(vec,tile*d))
            job.write_text(json.dumps(data,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_modern_tiled_single.nex"),str(backend)],cwd=work,
                             capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0,(q.stdout,q.stderr);return
            assert q.returncode==0,q.stderr
            lines=q.stdout.decode().strip().splitlines();assert lines[0]=="NEX-MODERN-TILED/1" and lines[-1]=="END NEX-MODERN-TILED/1"
            tiles=[]
            for line in lines[1:-1]:
                assert line.startswith("[") and line.endswith("]")
                tiles.append([float(v) for v in line[1:-1].replace(","," ").split()])
            assert [len(r) for r in tiles]==[min(tile,n-i)*d for i in range(0,n,tile)]
            return flat(tiles)
        for route in ((a.route,) if a.route else ("run","interpret")):
            outputs=[]
            for backend in ((0,1) if a.vision else (0,)):
                for tile,panel,ff in ((1,4,5),(3,7,4),(7,16,13)):
                    obj=dict(j,cfg=[n,heads,hd,h,tile,panel,ff,0])
                    y=call(route,obj,x,backend);maxerr=max(maxerr,near(y,want));outputs.append(y)
                obj=dict(j,mod=j["mod"][:2*d]+[0.]*d)
                near(call(route,obj,x,backend),x,0)
                other=x[:];other[:d]=[-v for v in other[:d]]
                y=call(route,j,other,backend);near(y,dense(j,p,other))
                assert max(abs(u-v) for u,v in zip(y[3*d:],want[3*d:]))>1e-8
                bad=dict(j,cfg=[n,heads,hd,h,3,0,5,0]);call(route,bad,x,backend,False)
                bad=dict(j,cfg=[n,heads,hd,h,3,4,0,0]);call(route,bad,x,backend,False)
                damaged=bytearray(raw);pos=offset+header["linear2.weight"]["data_offsets"][0]
                damaged[pos:pos+2]=b"\x80\x7f";asset.write_bytes(damaged)
                call(route,j,x,backend,False);asset.write_bytes(raw)
            results.append(outputs);print(route,"tiled single max absolute error",maxerr,flush=True)
        if not a.route:
            for u,v in zip(*results):near(u,v)
    print("PASS ranged BF16 single block: partition invariance, dense oracle, full context, zero gate and invalid data refusal")
if __name__=="__main__":main()
