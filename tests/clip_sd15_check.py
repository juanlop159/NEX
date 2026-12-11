#!/usr/bin/env python3
"""Pinned SD1.5 CLIP original-weight hidden-state oracle; torch test-only."""
import argparse,hashlib,json,math,pathlib,platform,shutil,subprocess,sys,tempfile,urllib.request
from taesd_check import measured,ROOT

REV="f03de327dd89b501a01da37fc5240cf4fdba85a1"
SHA="d008943c017f0092921106440254dbbe00b6a285f7883ec8ba160c3faad88334"
URL=f"https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/{REV}/text_encoder/model.safetensors"
CASES=([49406,3306,1002,49407],[49406,3306,1003,49407])
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()
def reference(path,case,full_context=False,ids_override=None,return_values=False):
    import torch
    from torch.nn import functional as F
    from safetensors import safe_open
    torch.set_num_threads(1)
    with safe_open(str(path),framework="pt",device="cpu") as p,torch.inference_mode():
        keys=set(p.keys())
        expected={"text_model.embeddings.token_embedding.weight","text_model.embeddings.position_embedding.weight","text_model.final_layer_norm.weight","text_model.final_layer_norm.bias"}
        for layer in range(12):
            base=f"text_model.encoder.layers.{layer}."
            for name in ("layer_norm1","layer_norm2","self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.out_proj","mlp.fc1","mlp.fc2"):
                expected.update((base+name+".weight",base+name+".bias"))
        assert keys in (expected,expected|{"text_model.embeddings.position_ids"}),sorted(keys^expected)
        if "text_model.embeddings.position_ids" in keys:
            pos=p.get_tensor("text_model.embeddings.position_ids")
            assert pos.dtype==torch.int64 and torch.equal(pos,torch.arange(77).reshape(1,77))
        def w(name): return p.get_tensor(name).to(torch.float64)
        def norm(x,name): return F.layer_norm(x,(768,),w(name+".weight"),w(name+".bias"),1e-5)
        def linear(x,name): return F.linear(x,w(name+".weight"),w(name+".bias"))
        ids=list(CASES[case] if ids_override is None else ids_override)
        if full_context: ids.extend([49407]*(77-len(ids)))
        assert 1<=len(ids)<=77 and all(0<=i<49408 for i in ids)
        tok=p.get_slice("text_model.embeddings.token_embedding.weight")
        x=torch.stack([tok[i:i+1][0] for i in ids]).to(torch.float64)+p.get_slice("text_model.embeddings.position_embedding.weight")[:len(ids)].to(torch.float64)
        for layer in range(12):
            base=f"text_model.encoder.layers.{layer}."
            a=norm(x,base+"layer_norm1")
            q,k,v=[linear(a,base+"self_attn."+name+"_proj").reshape(-1,12,64).transpose(0,1) for name in ("q","k","v")]
            scores=q@k.transpose(-1,-2)/8
            mask=torch.ones(len(ids),len(ids),dtype=torch.bool).triu(1)
            y=(torch.softmax(scores.masked_fill(mask,float("-inf")),dim=-1)@v).transpose(0,1).reshape(-1,768)
            r=x+linear(y,base+"self_attn.out_proj")
            ff=linear(norm(r,base+"layer_norm2"),base+"mlp.fc1")
            x=r+linear(ff*torch.sigmoid(1.702*ff),base+"mlp.fc2")
        x=norm(x,"text_model.final_layer_norm")
    assert tuple(x.shape)==(len(ids),768)
    values=x.reshape(-1).tolist()
    if return_values: return values
    print(json.dumps(values))
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=pathlib.Path,required=True); ap.add_argument("--download",action="store_true")
    ap.add_argument("--nex",type=pathlib.Path); ap.add_argument("--reference",type=int,choices=(0,1))
    ap.add_argument("--report",type=pathlib.Path); ap.add_argument("--timeout",type=int,default=1800)
    ap.add_argument("--mode",choices=("run","interpret","both"),default="run")
    ap.add_argument("--full-context",action="store_true")
    args=ap.parse_args(); path=args.weights.resolve()
    if args.download and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            name=pathlib.Path(f.name)
            try:
                with urllib.request.urlopen(URL,timeout=90) as r: shutil.copyfileobj(r,f)
                f.flush(); assert digest(name)==SHA
            except BaseException:
                name.unlink(missing_ok=True); raise
        name.replace(path)
    assert digest(path)==SHA,"checkpoint hash mismatch"
    if args.reference is not None: reference(path,args.reference,args.full_context); return
    assert args.nex and args.nex.is_file() and args.report and not args.report.exists()
    exe=args.nex.resolve(); src=ROOT/"tests/image_external/clip_sd15.nex"; runs=[]
    count=77*768 if args.full_context else 3072
    extra=["--full-context"] if args.full_context else []
    modes=("run","interpret") if args.mode=="both" else (args.mode,)
    with tempfile.TemporaryDirectory(prefix="nex-clip-") as tmp:
        work=pathlib.Path(tmp); (work/"clip-sd15.safetensors").symlink_to(path)
        previous={}
        for i in range(2):
            ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference",str(i),*extra],work,args.timeout)
            want=json.loads(ref); assert len(want)==count and all(map(math.isfinite,want))
            for mode in modes:
                out,stats=measured([str(exe),mode,str(src),str(i+2 if args.full_context else i)],work,args.timeout)
                lines=out.splitlines(); assert lines[-1]=="PASS SD15 CLIP text states"
                got=list(map(float,lines[:-1])); assert len(got)==count and all(map(math.isfinite,got))
                dif=[a-b for a,b in zip(got,want)]
                assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want)),(mode,i,max(map(abs,dif)))
                if i==0: previous[mode]=got
                else:
                    assert got[:1536]==previous[mode][:1536],"causal prefix changed"
                    assert sum(abs(a-b) for a,b in zip(got[1536:],previous[mode][1536:]))>1e-6
                runs.append(dict(stats,case=i,mode=mode,reference=refstats,activations=count,max_abs_error=max(map(abs,dif)),rmse=math.sqrt(math.fsum(v*v for v in dif)/len(dif))))
    report=dict(schema="nex-clip-sd15/1",checkpoint_revision=REV,checkpoint_sha256=SHA,source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),nex_binary_sha256=digest(exe),platform=platform.platform(),cases=CASES,positions=77 if args.full_context else 4,runs=runs,scope="original text encoder only, explicit IDs, FP64 independent oracle; not prompt-to-image or production latency")
    with args.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
