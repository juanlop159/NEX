#!/usr/bin/env python3
"""Pinned real BERT-Tiny hidden-state oracle; PyTorch is test-only."""
import argparse
import hashlib
import json
import math
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from taesd_check import measured, ROOT

REV="30b0a37ccaaa32f332884b96992754e246e48c5f"
SHA="7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414"
URL=f"https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/{REV}/model.safetensors"
CASES=([101,7592,2088,102],[101,7592,102,102])
SEGMENTS=([0,0,0,0],[0,0,1,1])

def reference(path,case):
    import torch
    from torch.nn import functional as F
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    p=load_file(str(path),device="cpu")
    prefix="bert." if "bert.embeddings.word_embeddings.weight" in p else ""
    def w(name):
        return p[prefix+name].to(torch.float64)
    def norm(x,name):
        suffixes=(".weight",".bias") if prefix+name+".weight" in p else (".gamma",".beta")
        return F.layer_norm(x,(128,),w(name+suffixes[0]),w(name+suffixes[1]),1e-12)
    def linear(x,name): return F.linear(x,w(name+".weight"),w(name+".bias"))
    with torch.inference_mode():
        ids=torch.tensor(CASES[case]); seg=torch.tensor(SEGMENTS[case])
        x=w("embeddings.word_embeddings.weight")[ids]+w("embeddings.token_type_embeddings.weight")[seg]+w("embeddings.position_embeddings.weight")[:len(ids)]
        x=norm(x,"embeddings.LayerNorm")
        for i in range(2):
            base=f"encoder.layer.{i}."
            q,k,v=[linear(x,base+"attention.self."+name).reshape(-1,2,64).transpose(0,1) for name in ("query","key","value")]
            a=(torch.softmax(q@k.transpose(-1,-2)/math.sqrt(64),dim=-1)@v).transpose(0,1).reshape(-1,128)
            x=norm(x+linear(a,base+"attention.output.dense"),base+"attention.output.LayerNorm")
            ff=F.gelu(linear(x,base+"intermediate.dense"),approximate="none")
            x=norm(x+linear(ff,base+"output.dense"),base+"output.LayerNorm")
    assert tuple(x.shape)==(4,128)
    print(json.dumps(x.reshape(-1).tolist()))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=pathlib.Path,required=True)
    ap.add_argument("--download",action="store_true")
    ap.add_argument("--nex",type=pathlib.Path)
    ap.add_argument("--reference",type=int,choices=(0,1))
    ap.add_argument("--report",type=pathlib.Path)
    ap.add_argument("--timeout",type=int,default=900)
    args=ap.parse_args()
    path=args.weights.resolve()
    if args.download and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
            name=pathlib.Path(tmp.name)
            try:
                with urllib.request.urlopen(URL,timeout=90) as response:
                    shutil.copyfileobj(response,tmp)
                tmp.flush()
                assert digest(name)==SHA,"checkpoint hash mismatch"
            except BaseException:
                name.unlink(missing_ok=True); raise
        name.replace(path)
    assert digest(path)==SHA,"checkpoint hash mismatch"
    if args.reference is not None:
        reference(path,args.reference); return
    assert args.nex and args.nex.is_file() and args.report and not args.report.exists()
    exe=args.nex.resolve(); src=ROOT/"tests"/"image_external"/"bert_tiny_encode.nex"
    runs=[]
    with tempfile.TemporaryDirectory(prefix="nex-bert-tiny-") as tmp:
        work=pathlib.Path(tmp)
        shutil.copyfile(path,work/"bert-tiny.safetensors")
        for i in range(2):
            ref,refstats=measured([sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference",str(i)],work,args.timeout)
            want=json.loads(ref); assert len(want)==512 and all(map(math.isfinite,want))
            for mode in ("run","interpret"):
                out,stats=measured([str(exe),mode,str(src),str(i)],work,args.timeout)
                lines=out.splitlines()
                assert lines[-1]=="PASS BERT-Tiny hidden states"
                got=list(map(float,lines[:-1]))
                assert len(got)==512 and all(map(math.isfinite,got))
                diff=[a-b for a,b in zip(got,want)]
                assert all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9) for a,b in zip(got,want)),(mode,i,max(map(abs,diff)))
                runs.append(dict(stats,case=i,mode=mode,reference=refstats,
                                 max_abs_error=max(map(abs,diff)),rmse=math.sqrt(math.fsum(d*d for d in diff)/512),activations=512))
    report={"schema":"nex-bert-tiny/1","checkpoint_revision":REV,"checkpoint_sha256":SHA,"license":"Apache-2.0",
            "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "nex_binary_sha256":digest(exe),"platform":platform.platform(),"machine":platform.machine(),
            "cases":[{"ids":a,"segments":b} for a,b in zip(CASES,SEGMENTS)],"runs":runs,
            "scope":"unpadded explicit token IDs, two hosted routes, independent PyTorch FP64 layer math, cold process RSS/wall time; no tokenizer or semantic image quality claim"}
    with args.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
