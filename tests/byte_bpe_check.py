"""Independent ranked-pair BPE oracle with byte-exact round trips."""
import pathlib
import random
import subprocess
import sys
import tempfile

RULES=[(97,98),(256,97),(97,97),(258,258),(195,169),(240,159),(261,153),(262,130)]
RANK={p:r for r,p in enumerate(RULES)}
def reference(raw):
    ids=list(raw)
    while len(ids)>1:
        candidates=set(zip(ids,ids[1:])) & RANK.keys()
        if not candidates: break
        pair=min(candidates,key=RANK.__getitem__)
        merged=[]
        i=0
        while i<len(ids):
            if tuple(ids[i:i+2])==pair:
                merged.append(256+RANK[pair]); i+=2
            else: merged.append(ids[i]); i+=1
        ids=merged
    return ids

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    source=pathlib.Path(__file__).with_name("byte_bpe.nex").resolve()
    rng=random.Random(4629)
    samples=[b"",b"a",b"ababa",b"aaaaaaa",b"\0\xff", "café 🙂".encode(),bytes(range(255)),b"a"*255]
    samples += [bytes(rng.choice((97,98,195,169,240,159,153,130,0,255)) for _ in range(rng.randrange(1,40))) for _ in range(40)]
    expected=[]
    for raw in samples:
        ids=reference(raw)
        expected.extend([len(ids),*ids])
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"bpe-fixture.bin").write_bytes(b"".join(bytes([len(s)])+s for s in samples))
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(source),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS byte BPE" and list(map(float,lines[:-1]))==expected,(mode,len(lines),len(expected))
            for n in range(1,6):
                r=run(n)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS byte BPE: {len(samples)} independent cases, byte-exact round trips, five refusals")
if __name__=="__main__": main()
