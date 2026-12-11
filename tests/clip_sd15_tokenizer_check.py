#!/usr/bin/env python3
"""Original revision CLIP ASCII token IDs vs independent HF tokenizer."""
import argparse,hashlib,json,pathlib,subprocess,tempfile,urllib.request
from taesd_check import ROOT,measured
REV="f03de327dd89b501a01da37fc5240cf4fdba85a1"
BASE=f"https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/{REV}/tokenizer"
CASES=["","A red fox in a snowy forest.","HELLO, world!!","It's 2026; we're here.","  a\t small\n blue bird  ","photorealistic, 35mm, soft light","can't won't I'll they've he'd I'm","...!? -- (a cat)"]
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    from transformers import CLIPTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nex",type=pathlib.Path,required=True); p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--timeout",type=int,default=600); a=p.parse_args()
    assert not a.report.exists(); exe=a.nex.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); hashes={}
        for source,target,cap in (("vocab.json","clip-vocab.json",2097152),("merges.txt","clip-merges.txt",1048576)):
            with urllib.request.urlopen(f"{BASE}/{source}",timeout=90) as r: data=r.read(cap+1)
            assert 0<len(data)<=cap
            hashes[source]=hashlib.sha256(data).hexdigest(); (d/target).write_bytes(data)
        vocab=json.loads((d/"clip-vocab.json").read_bytes())
        assert len(vocab)==49408 and set(vocab.values())==set(range(49408))
        assert vocab["<|startoftext|>"]==49406 and vocab["<|endoftext|>"]==49407
        tok=CLIPTokenizer(vocab_file=str(d/"clip-vocab.json"),merges_file=str(d/"clip-merges.txt"),model_max_length=77,pad_token="<|endoftext|>")
        want=[v for text in CASES for v in tok(text,padding="max_length",max_length=77,truncation=False)["input_ids"]]
        assert len(want)==616
        runs=[]
        for mode in ("run","interpret"):
            out,stats=measured([str(exe),mode,str(ROOT/"tests/image_external/clip_sd15_tokenizer.nex")],d,a.timeout)
            lines=out.splitlines(); assert lines[-1]=="PASS SD15 ASCII tokenizer"
            got=list(map(int,lines[:-1])); assert got==want,(mode,[(i,x,y) for i,(x,y) in enumerate(zip(got,want)) if x!=y][:20])
            runs.append(dict(stats,mode=mode,exact_ids=len(got)))
    report=dict(schema="nex-clip-tokenizer/1",revision=REV,observed_file_sha256=hashes,source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),cases=CASES,runs=runs,scope="pinned source revision, observed hashes not pre-pinned, ASCII subset only; no Unicode or generation quality")
    with a.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
