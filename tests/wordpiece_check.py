"""Independent ASCII WordPiece reference with fixture or pinned real vocabulary."""
import pathlib
import re
import string
import subprocess
import sys
import tempfile

PUNCT=set(string.punctuation)
SYNTHETIC=["[PAD]","[UNK]","[CLS]","[SEP]","hello","world",",","!","un","##aff","##able","nex","generates","images","a","##a"]
CASES=[b"",b"Hello, WORLD!",b"unaffable",b"unaffx",b"nex generates images",b"HELLO\tworld",b"a"*101,b"unknown!",b"a a a",b"hello-world"]
def reference(raw,words):
    vocab={v:i for i,v in enumerate(words)}
    ids=[vocab["[CLS]"]]
    # Independent regex pretokenisation of the deliberately ASCII-only scope.
    for word in re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]",raw.decode("ascii").lower()):
        if len(word)>100:
            ids.append(vocab["[UNK]"]); continue
        start=0; result=[]
        while start<len(word):
            matches=[(end,vocab[("##" if start else "")+word[start:end]]) for end in range(start+1,len(word)+1) if ("##" if start else "")+word[start:end] in vocab]
            if not matches:
                result=[vocab["[UNK]"]]; break
            start,token=max(matches); result.append(token)
        ids.extend(result)
    return ids+[vocab["[SEP]"]]

def check(variants,words):
    src=pathlib.Path(__file__).with_name("wordpiece.nex").resolve()
    expected=[]
    for raw in CASES:
        ids=reference(raw,words); expected.extend([len(ids),*ids])
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp)
        (work/"wordpiece-vocab.txt").write_text("\n".join(words)+"\n",encoding="utf-8")
        (work/"wordpiece-fixture.bin").write_bytes(b"".join(bytes([len(x)])+x for x in CASES))
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=900)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-300:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS ASCII WordPiece" and list(map(float,lines[:-1]))==expected,(mode,lines,expected)
            for n in range(1,5):
                (work/"wordpiece-invalid.bin").write_bytes("café".encode() if n==1 else b"a "*64)
                r=run(n)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS ASCII WordPiece: {len(words)} vocabulary entries, {len(CASES)} cases, four refusals")

def main(command=None):
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    check(variants,SYNTHETIC)
if __name__=="__main__": main()
