"""Independent original-layout two-layer CLIP reference, synthetic checkpoint."""
import math,pathlib,struct,subprocess,sys,tempfile
from weights_check import checkpoint,ent
def fixture():
    specs=[("text_model.embeddings.token_embedding.weight",(11,4)),("text_model.embeddings.position_embedding.weight",(5,4))]
    for layer in range(2):
        p=f"text_model.encoder.layers.{layer}."
        for name in ("layer_norm1","layer_norm2"):
            specs.extend((p+name+s,(4,)) for s in (".weight",".bias"))
        for name,di,do in [(f"self_attn.{n}_proj",4,4) for n in ("q","k","v","out")]+[("mlp.fc1",4,7),("mlp.fc2",7,4)]:
            specs.extend(((p+name+".weight",(do,di)),(p+name+".bias",(do,))))
    specs.extend((f"text_model.final_layer_norm.{s}",(4,)) for s in ("weight","bias"))
    header={}; payload=bytearray(); params={}
    for k,(name,shape) in enumerate(specs):
        values=[1+((j+k)%5-2)/16 if "norm" in name and name.endswith(".weight") else ((k*13+j*7)%37-18)/32 for j in range(math.prod(shape))]
        start=len(payload); payload.extend(struct.pack("<"+"e"*len(values),*values))
        header[name]=ent("F16",list(shape),start,len(payload)); params[name]=values
    # Legacy I64 buffer is not a learned weight. Only its exact arange is accepted.
    start=len(payload); payload.extend(struct.pack('<5q',*range(5)))
    header['text_model.embeddings.position_ids']=ent('I64',[1,5],start,len(payload))
    bad=bytearray(payload); bad[-8]=3
    extra=dict(header); extra['unexpected.integer']=extra.pop('text_model.embeddings.position_ids')
    return checkpoint(header,payload),params,checkpoint(header,bad),checkpoint(extra,payload)
def reference(p,ids):
    x=[[p["text_model.embeddings.token_embedding.weight"][i*4+j]+p["text_model.embeddings.position_embedding.weight"][r*4+j] for j in range(4)] for r,i in enumerate(ids)]
    def norm(a,name):
        out=[]
        for row in a:
            m=math.fsum(row)/4; den=math.sqrt(math.fsum((v-m)**2 for v in row)/4+1e-5)
            out.append([(v-m)/den*p[name+".weight"][j]+p[name+".bias"][j] for j,v in enumerate(row)])
        return out
    def linear(a,name):
        w,b=p[name+".weight"],p[name+".bias"]; di=len(a[0])
        return [[math.fsum(v*w[k*di+j] for j,v in enumerate(row))+b[k] for k in range(len(b))] for row in a]
    def add(a,b): return [[u+v for u,v in zip(r,s)] for r,s in zip(a,b)]
    for layer in range(2):
        base=f"text_model.encoder.layers.{layer}."
        a=norm(x,base+"layer_norm1")
        q,k,v=[linear(a,base+"self_attn."+n+"_proj") for n in ("q","k","v")]
        att=[]
        for i,row in enumerate(q):
            z=[]
            for h in range(2):
                s=[math.fsum(row[2*h+j]*key[2*h+j] for j in range(2))/math.sqrt(2) for key in k[:i+1]]
                e=[math.exp(v-max(s)) for v in s]; den=math.fsum(e)
                z.extend(math.fsum(e[t]*v[t][2*h+j] for t in range(i+1))/den for j in range(2))
            att.append(z)
        r=add(x,linear(att,base+"self_attn.out_proj"))
        ff=linear(norm(r,base+"layer_norm2"),base+"mlp.fc1")
        x=add(r,linear([[v/(1+math.exp(-1.702*v)) for v in row] for row in ff],base+"mlp.fc2"))
    return [v for row in norm(x,"text_model.final_layer_norm") for v in row]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("clip_text.nex").resolve(); data,p,bad,extra=fixture()
    a,b=reference(p,[1,5,7]),reference(p,[1,5,8]); assert a[:8]==b[:8] and sum(abs(x-y) for x,y in zip(a[8:],b[8:]))>1e-6
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"clip-fixture.safetensors").write_bytes(data)
        (pathlib.Path(tmp)/"clip-bad-position.safetensors").write_bytes(bad)
        (pathlib.Path(tmp)/"clip-bad-integer.safetensors").write_bytes(extra)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS CLIP text adapter"
            got=list(map(float,lines[:-1])); assert len(got)==24 and got[:8]==got[12:20]
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,a+b))
            for n in (1,2,3,4,5,6,7):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and ("assert" in r.stderr or "weights: invalid or unsupported safetensors" in r.stderr),(mode,n,r.stderr)
    print("PASS CLIP text: two original-layout layers, 24 independent values, exact chunk and causal parity, seven refusals")
if __name__=="__main__": main()
