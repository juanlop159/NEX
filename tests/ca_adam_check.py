"""Verify optimizer state against an independent scalar implementation."""
import argparse,pathlib,tempfile
from ca_adam_oracle import fixture
from film_test_io import run

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True);want=fixture()
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);routes=[];err=0.
        for b in ('run','interpret'):
            p=run(exe,b,'creator_ca_adam_probe.nex',d);assert p.returncode==0,p.stderr
            got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)==294
            err=max(err,max(abs(x-y) for x,y in zip(got,want)));assert err<1e-12;routes.append(p.stdout)
        assert routes[0]==routes[1]
    print(f'PASS Adam: 588 independent values across routes, max absolute difference {err:.17g}')
if __name__=='__main__':main()
