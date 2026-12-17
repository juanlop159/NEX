"""Exact residual addition oracle and private-buffer preservation."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile
from flux2_vae_check import parse_rgb

ROOT=Path(__file__).resolve().parents[1]
CASES=((1,1,1,1),(1,7,3,4),(5,3,8,7),(7,9,16,11),(32,32,32,127))

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path)
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        def invoke(route,case,mode):
            return subprocess.run([str(exe),route,str(ROOT/"tools/creator_flux2_owned_add_check.nex"),
                                   *map(str,(*case,mode))],cwd=tmp,capture_output=True,
                                  env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
        for case in CASES:
            h,w,c,tile=case
            want=[((i*13)%37-18)/16+((i*17)%41-20)/32 for i in range(h*w*c)]
            for route in ("run","interpret"):
                for mode in (0,1):
                    proc=invoke(route,case,mode)
                    got=parse_rgb(proc,"NEX-FLUX2-OWNED-ADD/1")
                    assert got==want,(case,route,mode)
                bad=invoke(route,case,2)
                assert bad.returncode!=0 and b"INVALID ACCEPTED" not in bad.stdout
            print(case,"PASS",flush=True)
    print("PASS private residual reuse, exact values, read-only operands and invalid-input refusal")
if __name__=="__main__":main()
