"""Dependency-free token preparation contract and strict modern prompt plan."""
import json
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import klein_tokenizer as kt
import klein_prompt_plan as kp

def refused(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError,OSError):return
    raise AssertionError("expected refusal")

class FixtureTokenizer:
    padding_side="right"
    pad_token_id=151643
    def __init__(self,n=7):self.n=n;self.prompt=None
    def apply_chat_template(self,messages,**opts):
        assert opts==dict(tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert len(messages)==1 and messages[0]["role"]=="user"
        self.prompt=messages[0]["content"];return "fixture:"+self.prompt
    def __call__(self,text,**opts):
        assert text=="fixture:"+self.prompt
        ids=list(range(self.n));mask=[1]*self.n
        if opts["padding"]=="max_length":
            assert opts==dict(padding="max_length",truncation=True,max_length=512,return_attention_mask=True)
            ids=ids[:512];mask=mask[:512]
            ids+=[self.pad_token_id]*(512-len(ids));mask+=[0]*(512-len(mask))
        else:assert opts==dict(padding=False,truncation=False,return_attention_mask=True)
        return dict(input_ids=ids,attention_mask=mask)

def main():
    if not __debug__:raise SystemExit("assertions required")
    prompt="Un niño bajo la lluvia, luz cálida — 猫"
    q=dict(schema=kp.SCHEMA,prompt=prompt,width=512,height=384,seed=17,
           budget=dict(wall_seconds=900,max_png_bytes=2097152))
    assert kp.request(kt.canonical(q))==q
    f=FixtureTokenizer();r=kt.encode(f,prompt)
    assert f.prompt==prompt and r["valid"]==7 and len(r["ids"])==512
    assert kt.encode(FixtureTokenizer(512),prompt)["valid"]==512
    refused(kt.encode,FixtureTokenizer(513),prompt)
    f.padding_side="left";refused(kt.encode,f,prompt)
    for bad in ("", " ", "a\x00b","x"*8193):refused(kt.prompt_text,bad)
    p=dict(schema=kp.PREPARED,**r,asset_manifest_sha256="a"*64,publisher=kt.MODEL,
           revision="b"*40,transformers_version="4.51.0",tokenizers_version="0.21.1",
           inference_executed=False,scope="fixture")
    assert kp.prepared(kt.canonical(p),q)==p
    job,plan=kp.compile_job(q,p)
    assert job["klein"]["opts"][:3]==[768,512,32] and job["klein"]["steps"]==4
    assert job["vae"]["patch_height"]==24 and job["vae"]["patch_width"]==32
    assert plan["job_sha256"]==kt.sha(kt.canonical(job))
    assert plan["rng"]==kp.RNG and not plan["inference_executed"]
    for bad in (dict(q,width=513),dict(q,height=65),dict(q,seed=True),dict(q,seed=0),
                dict(q,extra=1),dict(q,budget=dict(q["budget"],wall_seconds=3601))):
        refused(kp.request,kt.canonical(bad))
    for bad in (dict(p,valid=0),dict(p,ids=p["ids"][:-1]),dict(p,ids=p["ids"][:-1]+[42]),
                dict(p,prompt_sha256="c"*64),dict(p,inference_executed=True)):
        refused(kp.prepared,kt.canonical(bad),q)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);src=root/"source";dst=root/"staged";src.mkdir();dst.mkdir()
        data={"config.json":b'{"model_type":"qwen3"}',"tokenizer_config.json":b"{}","tokenizer.json":b"{}"}
        for name,raw in data.items():(src/name).write_bytes(raw)
        m=dict(schema="nex-qwen-tokenizer-assets/1",publisher=kt.MODEL,revision="1"*40,
               files={k:kt.sha(v) for k,v in data.items()},transformers_version="4.51.0",tokenizers_version="0.21.1")
        assert kt.manifest(kt.canonical(m))==m
        kt.stage(src,dst,m);assert {p.name:p.read_bytes() for p in dst.iterdir()}==data
        refused(kt.manifest,kt.canonical(dict(m,files=dict(m["files"],**{"../escape":"0"*64}))))
        (src/"tokenizer.json").write_bytes(b"tampered");refused(kt.stage,src,dst,m)
        (src/"tokenizer.json").write_bytes(data["tokenizer.json"])
        bad=b'{"model_type":"qwen3","auto_map":{"AutoTokenizer":"evil"}}'
        (src/"config.json").write_bytes(bad)
        refused(kt.stage,src,dst,dict(m,files=dict(m["files"],**{"config.json":kt.sha(bad)})))
    print("PASS offline token contract, Unicode, no truncation, pinned staging, strict seeded plan; fixture tokenizer only")
if __name__=="__main__":main()
