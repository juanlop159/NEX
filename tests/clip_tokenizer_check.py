"""Exact independent CLIP ASCII BPE fixture, no external tokenizer."""
import pathlib,subprocess,sys,tempfile
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("clip_tokenizer.nex").resolve()
    cases=[[],[5,6],[2,14,7,8,11],[5,5,6]]
    want=[v for c in cases for v in [15,*c,*([16]*(11-len(c)))]]
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr,r.stdout)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS CLIP ASCII tokenizer"
            assert list(map(int,lines[:-1]))==want,(mode,lines,want)
            for n in (1,2,3,4,5,6):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS CLIP ASCII BPE: 48 exact IDs, ranked merges, padding and six refusals")
if __name__=="__main__": main()
