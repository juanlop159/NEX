"""GELU comparison against independent standard-library erfc."""
import math
import pathlib
import subprocess
import sys
import tempfile

def main(command=None):
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("bert_gelu.nex").resolve()
    want=[x*.5*math.erfc(-x/math.sqrt(2)) for x in ((i-200)/10 for i in range(401))]
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS exact GELU reference"
            got=list(map(float,lines[:-1]))
            assert len(got)==len(want) and all(math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-10) for a,b in zip(got,want)),(mode,max(abs(a-b) for a,b in zip(got,want)))
            r=subprocess.run(prefix+[str(src),"1"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,r.stderr)
    print("PASS GELU: 401 independent erfc values and bounded input refusal")

if __name__=="__main__": main()
