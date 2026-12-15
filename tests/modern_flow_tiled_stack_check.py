"""Composition across separate immutable ranged checkpoint blocks."""
import argparse,json,os,pathlib,random,struct,subprocess,tempfile,sys
from modern_flow_tiled_double_check import fixture,checkpoint as double_checkpoint
from modern_flow_tiled_single_check import checkpoint as single_checkpoint
from modern_flow_oracle import rows,flat,stack
from modern_flow_check import near
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit("assertions required")
    ap=argparse.ArgumentParser();ap.add_argument("nex",type=pathlib.Path);ap.add_argument("--vision",action="store_true")
    ap.add_argument("--route",choices=("run","interpret"));ap.add_argument("--packed",action="store_true");a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,ip,tp,img,txt=fixture();ni,nt,heads,hd,h,*_=j["cfg"];d=heads*hd;n=ni+nt;out=6
    rng=random.Random(891)
    def w(n):return [rng.randint(-8,8)/64 for _ in range(n)]
    sp=[w(d*(3*d+2*h)),[1+v for v in w(hd)],[1+v for v in w(hd)],w((d+h)*d)]
    lastw=w(d*out);sm=[rng.uniform(-.25,.25) for _ in range(3*d)];lm=[rng.uniform(-.25,.25) for _ in range(2*d)]
    job=dict(j,schema="nex-modern-tiled-stack/1",double_count=1,single_count=1,smod=sm,lastmod=lm,output=out)
    ref=dict(j,cfg=[heads,hd,h,out,j["eps"],j["theta"]],img=img,txt=txt,double=[[ip,tp]],single=[sp],smod=sm,lastmod=lm,lastw=lastw)
    payload=b"".join(struct.pack("<H",struct.unpack("<I",struct.pack("<f",lastw[i*out+o]))[0]>>16) for o in range(out) for i in range(d))
    header=json.dumps({"readout.weight":{"dtype":"BF16","shape":[out,d],"data_offsets":[0,len(payload)]}},separators=(",",":")).encode()
    header+=b" "*(-len(header)%8);readout=struct.pack("<Q",len(header))+header+payload
    outputs=[];maxerr=0.
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp)
        files={"double-0.safetensors":double_checkpoint(j,ip,tp),"single-0.safetensors":single_checkpoint({"cfg":[n,heads,hd,h]},sp)[0],"readout.safetensors":readout}
        for name,raw in files.items():(work/name).write_bytes(raw)
        if a.packed:
            sys.path.insert(0,str(ROOT/"tools"));import pack_feature_major as pack
            pack.run("pack",work/"double-0.safetensors",work/"double-0.io.safetensors",
                     ["image.proj.weight","image.mlp_out.weight","text.proj.weight","text.mlp_out.weight"])
            pack.run("pack",work/"single-0.safetensors",work/"single-0.io.safetensors",["linear2.weight"])
        def call(route,obj,backend,ok=True):
            tile=obj["cfg"][5]
            (work/"modern-tiled-stack.json").write_text(json.dumps(dict(obj,image=rows(img,min(tile,ni)*d),text=rows(txt,min(tile,nt)*d)),allow_nan=False))
            def invoke(entry):
                return subprocess.run([str(exe),route,str(ROOT/"tools"/entry),str(backend)],cwd=work,
                                      capture_output=True,env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
            q=invoke("creator_modern_packed_stack.nex" if a.packed else "creator_modern_tiled_stack.nex")
            if a.packed and ok:
                baseline=invoke("creator_modern_tiled_stack.nex")
                assert baseline.returncode==0 and baseline.stdout==q.stdout,(baseline.stderr,q.stderr)
            if not ok:assert q.returncode!=0;return
            assert q.returncode==0,q.stderr
            ls=q.stdout.decode().strip().splitlines();assert ls[0]=="NEX-MODERN-TILED-STACK/1" and ls[-1]=="END NEX-MODERN-TILED-STACK/1"
            r=[[float(v) for v in x[1:-1].replace(","," ").split()] for x in ls[1:-1]]
            assert [len(x) for x in r]==[min(tile,ni-i)*out for i in range(0,ni,tile)]
            return flat(r)
        for route in ((a.route,) if a.route else ("run","interpret")):
            values=[]
            for backend in ((0,1) if a.vision else (0,)):
                for tile in (2,5):
                    obj=dict(job,cfg=[ni,nt,heads,hd,h,tile,7,4,0]);v=call(route,obj,backend);maxerr=max(maxerr,near(v,stack(ref)));values.append(v)
                obj=dict(job,double_count=0,single_count=0)
                v=call(route,obj,backend);near(v,stack(dict(ref,double=[],single=[])));values.append(v)
                call(route,dict(job,single_count=2),backend,False)
            outputs.append(values)
            for name,raw in files.items():assert (work/name).read_bytes()==raw
            print(route,"stack maximum error",maxerr,flush=True)
        if not a.route:
            for u,v in zip(*outputs):near(u,v)
    print("PASS tiled stack: independent oracle, unaligned text/image boundaries, immutable checkpoint files and missing layer refusal")
if __name__=="__main__":main()
