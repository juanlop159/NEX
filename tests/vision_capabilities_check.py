"""Check actual primitive arities for default and optional Vision executables."""
import argparse,pathlib,sys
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
    print("PASS actual host capability handshake",r)
if __name__=="__main__":main()
