"""Refuse mixed branches and mismatched optical and geometry inputs in an offline pass."""
from pathlib import Path
import argparse
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path)
    p.add_argument('cache',type=Path)
    p.add_argument('point',type=Path,help='competing center mark, same take')
    p.add_argument('zero',type=Path,help='zero-strength control')
    p.add_argument('full',type=Path,help='full-strength jaw correction')
    args=p.parse_args()
    tool=Path(__file__).resolve().parents[1]/'actuar'
    with tempfile.TemporaryDirectory() as folder:
        for k,(tokens,reason) in enumerate([
                    (['--menton',args.zero],'inconsistent geometry'),
                    (['--pases',args.point,args.full],'different reverse shot'),
                    (['--menton',args.full,'--contraplano'],'not allowed'),
                    (['--pases',args.point,args.full,'--menton',args.full],'not allowed')]):
            out=Path(folder)/str(k)
            r=subprocess.run([sys.executable,tool,args.scene,'--cache',args.cache,*tokens,'-o',out],
                             capture_output=True,text=True,timeout=90)
            assert r.returncode and reason in r.stderr,(k,r.stdout,r.stderr)
            assert not (out/'final').exists()
    print('PASS mismatched strength, wrong score and two ambiguous commands')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
