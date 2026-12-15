"""Ranged double block with unequal modality lengths and shared attention."""
import argparse,json,os,pathlib,random,struct,subprocess,tempfile
from modern_flow_oracle import rows,flat,linear,norm,qkv,attention,swiglu,gated
from modern_flow_check import near
ROOT=pathlib.Path(__file__).resolve().parents[1]
def fixture():
    rng=random.Random(883);ni,nt,heads,hd,h=5,3,2,8,11;d=heads*hd
    def w(n):return [rng.randint(-8,8)/64 for _ in range(n)]
    def g():return [1+rng.randint(-4,4)/32 for _ in range(hd)]
    def p():return [w(d*3*d),g(),g(),w(d*d),w(d*2*h),w(h*d)]
    def x(n):return [rng.uniform(-1,1) for _ in range(n*d)]
    ids=[[0,0,0,i] for i in range(nt)]+[[0,i//3,i%3,0] for i in range(ni)]
    j=dict(schema="nex-modern-tiled-double/1",cfg=[ni,nt,heads,hd,h,3,7,4,0],
        ids=flat(ids),axes=[2,2,2,2],theta=2000,eps=1e-6,
        imod=[rng.uniform(-.25,.25) for _ in range(6*d)],tmod=[rng.uniform(-.25,.25) for _ in range(6*d)])
    return j,p(),p(),x(ni),x(nt)
def dense(j,ip,tp,img,txt):
    ni,nt,heads,hd,h,*_=j["cfg"];d=heads*hd;eps=j["eps"];im,tm=j["imod"],j["tmod"]
    img,txt=rows(img,d),rows(txt,d)
    iq=qkv(linear(norm(img,im[:3*d],eps),ip[0],3*d),ip[1],ip[2],heads,hd,eps)
    tq=qkv(linear(norm(txt,tm[:3*d],eps),tp[0],3*d),tp[1],tp[2],heads,hd,eps)
    y=attention(*[a+b for a,b in zip(tq,iq)],rows(j["ids"],4),j["axes"],heads,hd,j["theta"])
    def finish(x,y,p,m):
        r=gated(x,linear(y,p[3],d),m[:3*d]);z=swiglu(linear(norm(r,m[3*d:],eps),p[4],2*h))
        return flat(gated(r,linear(z,p[5],d),m[3*d:]))
    return [finish(img,y[nt:],ip,im),finish(txt,y[:nt],tp,tm)]
def checkpoint(j,ip,tp):
    _,_,heads,hd,h,*_=j["cfg"];d=heads*hd;header={};payload=bytearray()
    def oi(w,di,co):return [w[i*co+o] for o in range(co) for i in range(di)]
    for prefix,p in (("image",ip),("text",tp)):
        fields=[("qkv.weight",[3*d,d],oi(p[0],d,3*d)),("q_norm.weight",[hd],p[1]),("k_norm.weight",[hd],p[2]),
                ("proj.weight",[d,d],oi(p[3],d,d)),("mlp_in.weight",[2*h,d],oi(p[4],d,2*h)),("mlp_out.weight",[d,h],oi(p[5],h,d))]
        for name,shape,v in fields:
            start=len(payload)
            for z in v:
                bits=struct.unpack("<I",struct.pack("<f",z))[0];assert bits&65535==0
                payload.extend(struct.pack("<H",bits>>16))
            header[prefix+"."+name]=dict(dtype="BF16",shape=shape,data_offsets=[start,len(payload)])
    raw=json.dumps(header,separators=(",",":")).encode();raw+=b" "*(-len(raw)%8)
    return struct.pack("<Q",len(raw))+raw+payload
def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=pathlib.Path);p.add_argument("--vision",action="store_true")
    p.add_argument("--route",choices=("run","interpret"));a=p.parse_args()
    exe=a.nex.resolve(strict=True);j,ip,tp,img,txt=fixture();ni,nt,heads,hd,h,*_=j["cfg"];d=heads*hd
    want=dense(j,ip,tp,img,txt);maxerr=0.;outputs=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp);(work/"modern-tiled-double.safetensors").write_bytes(checkpoint(j,ip,tp));path=work/"modern-tiled-double.json"
        def call(route,obj,x,y,backend,ok=True):
            tile=obj["cfg"][5];data=dict(obj,image=rows(x,min(tile,ni)*d),text=rows(y,min(tile,nt)*d))
            path.write_text(json.dumps(data,allow_nan=False))
            q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_modern_tiled_double.nex"),str(backend)],
                             cwd=work,capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            lines=q.stdout.decode().strip().splitlines()
            assert lines[:2]==["NEX-MODERN-TILED-DOUBLE/1","IMAGE"] and lines[-1]=="END NEX-MODERN-TILED-DOUBLE/1"
            split=lines.index("TEXT")
            def unpack(ls,n):
                a=[[float(v) for v in r[1:-1].replace(","," ").split()] for r in ls]
                assert all(r.startswith("[") and r.endswith("]") for r in ls)
                assert [len(r) for r in a]==[min(tile,n-i)*d for i in range(0,n,tile)]
                return flat(a)
            return [unpack(lines[2:split],ni),unpack(lines[split+1:-1],nt)]
        for route in ((a.route,) if a.route else ("run","interpret")):
            got=[]
            for backend in ((0,1) if a.vision else (0,)):
                for tile,panel,ff in ((2,5,4),(6,16,11)):
                    obj=dict(j,cfg=[ni,nt,heads,hd,h,tile,panel,ff,0]);r=call(route,obj,img,txt,backend)
                    for u,v in zip(r,want):maxerr=max(maxerr,near(u,v))
                    got.append(r)
                other=[-v for v in txt];r=call(route,j,img,other,backend)
                for u,v in zip(r,dense(j,ip,tp,img,other)):near(u,v)
                assert max(abs(u-v) for u,v in zip(r[0],want[0]))>1e-8
                zero=lambda m:m[:2*d]+[0.]*d+m[3*d:5*d]+[0.]*d
                r=call(route,dict(j,imod=zero(j["imod"]),tmod=zero(j["tmod"])),img,txt,backend)
                near(r[0],img,0);near(r[1],txt,0)
                call(route,dict(j,axes=[2,2,2]),img,txt,backend,False)
            outputs.append(got);print(route,"tiled dual max absolute error",maxerr,flush=True)
        if not a.route:
            for u,v in zip(*outputs):
                for q,r in zip(u,v):near(q,r)
    print("PASS tiled dual stream: ragged modalities, dense oracle, text-to-image sensitivity and zero gates")
if __name__=="__main__":main()
