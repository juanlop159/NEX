"""Pinned ASCII prompt ingestion for the hosted Creator diagnostic.
Only NEX performs tokenization. No model inference, no network access."""
import hashlib,json,pathlib,subprocess,tempfile
from clip_sd15_tokenizer_check import PINNED
from taesd_check import ROOT

def prompt_bytes(path):
    with pathlib.Path(path).open("rb") as f: raw=f.read(257)
    assert len(raw)<=256,"ASCII prompt exceeds NEX tokenizer byte limit"
    assert all(b in (9,10,13) or 32<=b<=126 for b in raw),"unsupported non-ASCII/control byte"
    assert not any(b in raw for b in (b"&",b"<",b">")),"unsupported HTML/special-token syntax"
    return raw

def pinned_bytes(path,name,limit):
    with pathlib.Path(path).open("rb") as f: raw=f.read(limit+1)
    assert 0<len(raw)<=limit and hashlib.sha256(raw).hexdigest()==PINNED[name],f"{name}: invalid size or hash"
    return raw

def parse_ids(stdout):
    lines=stdout.splitlines()
    assert len(lines)==154,"expected exactly two 77-position contexts"
    assert all(s.isascii() and s.isdecimal() and 1<=len(s)<=5 for s in lines)
    ids=list(map(int,lines))
    assert all(0<=v<49408 for v in ids)
    pos,neg=ids[:77],ids[77:]
    for seq in (pos,neg):
        assert seq[0]==49406 and 49407 in seq[1:]
        end=seq.index(49407)
        assert 49406 not in seq[1:] and all(v==49407 for v in seq[end:])
    return pos,neg

def tokenize_prompt(exe,prompt,negative,vocab,merges,timeout):
    assert timeout>0
    p=prompt_bytes(prompt); n=prompt_bytes(negative) if negative is not None else b""
    v=pinned_bytes(vocab,"vocab.json",2097152)
    m=pinned_bytes(merges,"merges.txt",1048576)
    # Copy already verified bytes; never re-read mutable source paths in NEX.
    with tempfile.TemporaryDirectory(prefix="nex-prompt-") as tmp:
        d=pathlib.Path(tmp)
        for name,raw in (("prompt.txt",p),("negative.txt",n),("clip-vocab.json",v),("clip-merges.txt",m)):
            (d/name).write_bytes(raw)
        (d/"sd15-prompt.json").write_text(json.dumps(dict(seed=17,steps=2,guidance=1)))
        r=subprocess.run([str(pathlib.Path(exe).resolve()),"run",str(ROOT/"tools/creator_sd15_prompt.nex"),"1"],
                         cwd=d,capture_output=True,text=True,timeout=timeout)
        assert r.returncode==0,("NEX tokenization failed",r.stderr)
        pos,neg=parse_ids(r.stdout)
        assert not (d/"sd15.png").exists()
    proof=dict(tokenizer="nex-clip-ascii/1",vocab_sha256=PINNED["vocab.json"],merges_sha256=PINNED["merges.txt"],
               positive_prompt_sha256=hashlib.sha256(p).hexdigest(),negative_prompt_sha256=hashlib.sha256(n).hexdigest())
    return pos,neg,proof
