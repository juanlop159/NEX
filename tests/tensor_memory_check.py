"""Independent array difference and overlap-copy oracle."""
import pathlib
import subprocess
import sys
import tempfile

def expected():
    a=list(range(-6,6)); b=a.copy(); b[2:12]=b[:10]
    out=[1,0,0,1,*b]
    b[:10]=b[2:12]; out.extend(b)
    b[4:9]=a[3:8]; out.extend(b)
    return out

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_memory.nex").resolve()
    want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS native tensor memory primitives"
            assert list(map(float,lines[:-1]))==want,(mode,lines,want)
            for n,diag in ((1,"tensor_diff: shape limit"),(2,"tensor_diff: shape limit"),(3,"tensor_diff: assert nonfinite"),(4,"tensor_blit: invalid span"),(5,"tensor_blit: invalid span"),(6,"tensor_blit: invalid span"),(7,"tensor_blit: expected arrays")):
                r=run(n); assert r.returncode==1 and not r.stdout and diag in r.stderr,(mode,n,r.stderr)
    print("PASS tensor memory: 40 exact values, overlap both directions, zero span, seven refusals")
if __name__=="__main__": main()
