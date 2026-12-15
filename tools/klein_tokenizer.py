"""Optional, offline Qwen tokenizer adapter; no model or remote inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

MAX=32*1024*1024
FILES={"tokenizer.json","tokenizer_config.json","config.json"}
OPTIONAL={"chat_template.jinja","special_tokens_map.json","added_tokens.json","vocab.json","merges.txt"}
HEX=re.compile(r"[0-9a-f]{64}\Z")
REV=re.compile(r"[0-9a-f]{40}\Z")
MODEL="Qwen/Qwen3-4B-FP8"
def need(ok,msg):
    if not ok:raise ValueError(msg)
def canonical(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=True,separators=(",",":"),allow_nan=False).encode()
def unique(pairs):
    x={}
    for k,v in pairs:
        need(k not in x,"duplicate field");x[k]=v
    return x
def parse(raw):
    x=json.loads(raw.decode("utf-8"),object_pairs_hook=unique);canonical(x);return x
def read(path,limit):
    need(path.is_file() and not path.is_symlink(),"expected regular file")
    with path.open("rb") as f:raw=f.read(limit+1)
    need(len(raw)<=limit,"file too large");return raw
def sha(raw):return hashlib.sha256(raw).hexdigest()
def manifest(raw):
    q=parse(raw)
    need(type(q) is dict and set(q)=={"schema","publisher","revision","files","transformers_version","tokenizers_version"} and
         q["schema"]=="nex-qwen-tokenizer-assets/1" and q["publisher"]==MODEL,"invalid tokenizer manifest")
    need(type(q["revision"]) is str and REV.fullmatch(q["revision"]),"explicit publisher revision required")
    files=q["files"]
    need(type(files) is dict and FILES<=set(files)<=FILES|OPTIONAL,"invalid tokenizer file set")
    need(all(type(v) is str and HEX.fullmatch(v) for v in files.values()),"invalid tokenizer hash")
    for k in ("transformers_version","tokenizers_version"):
        need(type(q[k]) is str and re.fullmatch(r"[0-9][A-Za-z0-9.+-]{0,63}",q[k]),"invalid package version")
    return q
def stage(source,dest,q):
    total=0
    for name,expected in sorted(q["files"].items()):
        raw=read(source/name,MAX);total+=len(raw)
        need(total<=64*1024*1024 and sha(raw)==expected,"tokenizer file hash/budget mismatch: "+name)
        (dest/name).write_bytes(raw)
    for name in ("config.json","tokenizer_config.json"):
        obj=parse((dest/name).read_bytes());need(type(obj) is dict and not obj.get("auto_map"),"custom tokenizer code is unsupported")
    need(parse((dest/"config.json").read_bytes()).get("model_type")=="qwen3","wrong model type")
def prompt_text(text):
    need(type(text) is str and 0<len(text.encode("utf-8"))<=8192 and text.strip(),"invalid prompt")
    need(not any(ord(c)<32 and c not in "\n\t" for c in text),"unsupported prompt control character")
    return text
def encode(tok,text):
    text=prompt_text(text)
    need(tok.padding_side=="right","right padding required")
    need(type(tok.pad_token_id) is int and 0<=tok.pad_token_id<151936,"invalid padding token")
    rendered=tok.apply_chat_template([{"role":"user","content":text}],
                                    tokenize=False,add_generation_prompt=True,enable_thinking=False)
    need(type(rendered) is str and len(rendered.encode("utf-8"))<=65536,"invalid rendered template")
    result=tok(rendered,padding=False,truncation=False,return_attention_mask=True)
    ids=result["input_ids"];mask=result["attention_mask"]
    need(type(ids) is list and 1<=len(ids)<=512 and all(type(i) is int and 0<=i<151936 for i in ids),
         "prompt exceeds 512 tokens or tokenizer returned invalid IDs; shorten explicitly")
    need(type(mask) is list and mask==[1]*len(ids),"unexpected unpadded attention mask")
    n=len(ids);expected=ids+[tok.pad_token_id]*(512-n)
    padded=tok(rendered,padding="max_length",truncation=True,max_length=512,return_attention_mask=True)
    need(padded["input_ids"]==expected and padded["attention_mask"]==[1]*n+[0]*(512-n),
         "publisher padding differs")
    return dict(ids=expected,valid=n,template_sha256=sha(rendered.encode("utf-8")),prompt_sha256=sha(text.encode("utf-8")))
def load_and_encode(source,manifest_raw,text):
    q=manifest(manifest_raw);prompt_text(text)
    # Set before import; explicit local-only loader and no remote custom code.
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
    import transformers
    import tokenizers
    need(transformers.__version__==q["transformers_version"] and tokenizers.__version__==q["tokenizers_version"],
         "tokenizer package version differs from approved manifest")
    with tempfile.TemporaryDirectory(prefix="nex-tokenizer-") as tmp:
        dest=Path(tmp);stage(source,dest,q)
        tok=transformers.AutoTokenizer.from_pretrained(str(dest),local_files_only=True,trust_remote_code=False,use_fast=True)
        need(tok.is_fast,"fast tokenizer required for this adapter")
        special=list(tok.all_special_tokens)
        need(not any(s and s in text for s in special),"literal special token in prompt is unsupported")
        result=encode(tok,text)
    return dict(schema="nex-qwen-prepared/1",**result,asset_manifest_sha256=sha(canonical(q)),
                publisher=q["publisher"],revision=q["revision"],transformers_version=q["transformers_version"],
                tokenizers_version=q["tokenizers_version"],inference_executed=False,
                scope="operator-pinned tokenizer only; no independent publisher parity claim")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("assets",type=Path);p.add_argument("manifest",type=Path);p.add_argument("prompt",type=Path)
    a=p.parse_args()
    try:print(canonical(load_and_encode(a.assets,read(a.manifest,16384),read(a.prompt,8192).decode("utf-8"))).decode("ascii"))
    except (OSError,ValueError,TypeError,KeyError,ImportError,RuntimeError,RecursionError) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
