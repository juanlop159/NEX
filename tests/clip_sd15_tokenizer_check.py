#!/usr/bin/env python3
"""Original revision CLIP ASCII token IDs vs independent HF tokenizer."""
import argparse,hashlib,json,pathlib,subprocess,tempfile,urllib.request
from taesd_check import ROOT,measured
REV="f03de327dd89b501a01da37fc5240cf4fdba85a1"
BASE=f"https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/{REV}/tokenizer"
PINNED={"vocab.json":"e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349","merges.txt":"9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"}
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
            hashes[source]=hashlib.sha256(data).hexdigest()
            assert hashes[source]==PINNED[source],f"{source}: hash mismatch"
            (d/target).write_bytes(data)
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
        # Real agent-facing prompt ingestion with already pinned local assets.
        from sd15_prompt_input import tokenize_prompt
        (d/"agent-positive.txt").write_text(CASES[1],encoding="ascii")
        (d/"agent-negative.txt").write_text(CASES[2],encoding="ascii")
        pos,neg,proof=tokenize_prompt(exe,d/"agent-positive.txt",d/"agent-negative.txt",d/"clip-vocab.json",d/"clip-merges.txt",a.timeout)
        assert pos==want[77:154] and neg==want[154:231]
        assert proof["positive_prompt_sha256"]==hashlib.sha256(CASES[1].encode("ascii")).hexdigest()
        assert proof["negative_prompt_sha256"]==hashlib.sha256(CASES[2].encode("ascii")).hexdigest()
    report=dict(schema="nex-clip-tokenizer/1",revision=REV,verified_file_sha256=hashes,source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),cases=CASES,runs=runs,agent_prompt_ids_exact=154,scope="pinned source revision and exact file hashes, ASCII subset only; no Unicode or generation quality")
    with a.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
