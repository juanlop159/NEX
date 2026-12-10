"""Independent integer RNG state and schedule oracle (no model needed)."""
import pathlib,subprocess,sys,tempfile
from decimal import Decimal
def expected():
    state=17; out=[]
    for _ in range(4):
        for _ in range(3072): state=state*16807%2147483647
        out.append(state)
    for n in range(2,65):
        for i in range(n):
            out.extend(((n-1-i)*(1000//n),(2*999*(n-1-i)+n-1)//(2*(n-1))))
    return out
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("creator_stream_sample.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS streamed sampler primitives"
            assert len(lines)-1==len(want)
            assert all(Decimal(token)==value for token,value in zip(lines[:-1],want))
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS streaming sampler: {len(want)} integer values, 12,288 exact noise values in NEX, four refusals")
if __name__=="__main__": main()
