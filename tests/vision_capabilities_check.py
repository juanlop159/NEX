"""Check actual primitive arities for default and optional Vision executables."""
import argparse,pathlib,sys,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from vision_capabilities import capabilities,require_capabilities,ARITIES
def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=pathlib.Path);p.add_argument("--available",choices=("yes","no"),required=True)
    a=p.parse_args();exe=a.nex.resolve(strict=True);r=capabilities(exe);expect=a.available=="yes"
    assert r["available"]==expect,r
    if expect:assert r["arities"]==ARITIES and require_capabilities(exe)==r
    else:
        assert r["arities"]==dict.fromkeys(ARITIES,-1)
        try:require_capabilities(exe)
        except ValueError:pass
        else:raise AssertionError("incompatible host admitted")
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp);out=d/"must-not-exist"
            q=subprocess.run([sys.executable,"-B",str(ROOT/"tools/creator_alpha.py"),"render",str(ROOT/"examples/creator/alpha-smoke.json"),"--nex",str(exe),"--weights",str(d),"--tokenizer",str(d),"--out",str(out)],capture_output=True,timeout=90)
            assert q.returncode==1 and b"host lacks Vision inference primitives" in q.stdout and not out.exists(),(q.stdout,q.stderr)
    print("PASS actual host capability handshake",r)
if __name__=="__main__":main()
