"""Independent orthotropic thin plate oracle; optional hosted NEX parity."""
import argparse
import json
import math
import pathlib
import random
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROBE = ROOT / "tests/audio_orthotropic_probe.nex"


def resolve(s):
    assert len(s) == 13 and all(type(v) is int for v in s)
    a,b,h,rho,ex,ey,g,nu,m,n,decay,gain,exchange = s
    assert 50000 <= min(a,b) <= max(a,b) <= 3000000
    assert 100 <= h <= 50000 and 20*h*m <= a and 20*h*n <= b
    assert 100 <= rho <= 22000 and 100 <= ey <= ex <= 500000
    assert 10 <= g <= 500000 and 0 <= nu <= 4900
    assert 1 <= m <= 16 and 1 <= n <= 16
    # Eliminate bending thickness and use cycles-per-metre rather than
    # angular spatial wavenumbers; independent algebraic arrangement.
    p = m/(a*1e-6)
    q = n/(b*1e-6)
    v = nu/10000
    c = 1-v*v*ey/ex
    spectral = (ex*p**4 + 2*v*ey*p*p*q*q + ey*q**4)/c + 4*g*p*p*q*q
    f = math.pi/2 * h*1e-6 * math.sqrt(1e6*spectral/(12*rho))
    mhz = math.floor(f*1000+.5)
    assert 20000 <= mhz <= 12000000
    assert 100 <= decay <= 100000 and 0 < abs(gain) <= 16384 and exchange in (0,1)
    return [mhz,decay,gain,exchange]


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex", nargs="?", type=pathlib.Path)
    args = ap.parse_args()
    iso = [600000,400000,5000,600,10000,10000,4000,2500,2,1,20000,8192,0]
    a,b,h,rho,e,_,_,v,m,n,*_ = iso
    hz = math.pi/2 * h*1e-6 * math.sqrt(e*1e6/(12*rho*(1-(v/10000)**2))) * ((m/(a*1e-6))**2+(n/(b*1e-6))**2)
    assert resolve(iso)[0] == math.floor(hz*1000+.5)
    wood = [600000,400000,5000,450,12000,800,700,3000,2,1,20000,8192,0]
    assert resolve(wood)==[141381,20000,8192,0]
    low = wood.copy(); low[4] = 6000
    assert resolve(wood)[0] > resolve(low)[0]
    thick = wood.copy(); thick[2] *= 2
    assert abs(resolve(thick)[0]-2*resolve(wood)[0]) <= 1
    rng = random.Random(9831)
    good = [iso,wood,low,thick]
    for _ in range(128):
        s = [rng.randrange(450000,900001),rng.randrange(300000,650001),
             rng.randrange(2000,7001),rng.randrange(350,850),rng.randrange(6000,15001),
             rng.randrange(500,2001),rng.randrange(300,1501),rng.randrange(1000,4001),
             rng.randrange(1,5),rng.randrange(1,5),10000,4096,0]
        try: resolve(s)
        except AssertionError: continue
        good.append(s)
    bad = []
    for k,val in [(0,0),(2,50000),(3,0),(4,0),(5,13000),(6,0),(7,5000),
                  (8,0),(9,17),(10,0),(11,0),(12,2),(6,10.5)]:
        s = wood.copy(); s[k] = val; bad.append(s)
    for s in bad:
        try: resolve(s)
        except AssertionError: continue
        raise AssertionError("invalid material admitted")
    print(f"PASS orthotropic host oracle: {len(good)} modes, {len(bad)} refusals")
    if args.nex is None: return
    exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)
        for backend in ("run","interpret"):
            for s in good+bad:
                (path/"orthotropic-probe.json").write_text(json.dumps(s))
                p=subprocess.run([str(exe),backend,str(PROBE)],cwd=path,
                                 capture_output=True,text=True,timeout=60)
                if s in bad:
                    assert p.returncode and not p.stdout,(s,p.stdout,p.stderr)
                else:
                    assert p.returncode==0,(s,p.stderr)
                    assert list(map(float,p.stdout.splitlines()))==resolve(s),(s,p.stdout)
    print(f"PASS NEX orthotropic parity: {2*len(good)} modes, {2*len(bad)} refusals")


if __name__ == "__main__":
    main()
