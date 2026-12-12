"""Exact piecewise tempo integration against rational reference."""
import argparse,json,pathlib,random,subprocess,tempfile
from fractions import Fraction
from sd15_audio_score import tempo_map,boundary,unrounded

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_tempo_probe.nex"

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("nex",nargs="?",type=pathlib.Path)
    a=ap.parse_args()
    g=tempo_map(480,[[0,500000],[480,250000]])
    assert [boundary(g,t) for t in (0,240,480,720,960)]==[0,12000,24000,30000,36000]
    rng=random.Random(983); jobs=[]
    for _ in range(32):
        keys=[[0,rng.randint(150000,3000000)]]+[[t,rng.randint(150000,3000000)] for t in sorted(rng.sample(range(1,480000),7))]
        ticks=sorted({0,480000,*[k[0] for k in keys],*rng.sample(range(480001),64)})
        tpq=rng.randint(24,9600); g=tempo_map(tpq,keys)
        vals=[boundary(g,t) for t in ticks]
        assert all(a<=b for a,b in zip(vals,vals[1:]))
        assert all(abs(Fraction(v)-unrounded(g,t))<=Fraction(1,2) for t,v in zip(ticks,vals))
        jobs.append(dict(tpq=tpq,keys=keys,ticks=ticks))
    bad=[dict(tpq=0,keys=[[0,500000]],ticks=[0]),
         dict(tpq=480,keys=[],ticks=[0]),
         dict(tpq=480,keys=[[1,500000]],ticks=[0]),
         dict(tpq=480,keys=[[0,500000],[0,250000]],ticks=[0]),
         dict(tpq=480,keys=[[0,149999]],ticks=[0]),
         dict(tpq=480,keys=[[0,3000001]],ticks=[0]),
         dict(tpq=480,keys=[[0,500000]],ticks=[480001])]
    for j in bad:
        try: g=tempo_map(j["tpq"],j["keys"]); [boundary(g,t) for t in j["ticks"]]
        except AssertionError: pass
        else: raise AssertionError("bad tempo accepted")
    print("PASS mapped tempo host: 32 randomized maps, seven refusals",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); count=0
        for backend in ("run","interpret"):
            for j in jobs:
                (d/"tempo-probe.json").write_text(json.dumps(j))
                r=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=60)
                assert r.returncode==0,r.stderr
                g=tempo_map(j["tpq"],j["keys"])
                want=[boundary(g,t) for t in j["ticks"]]
                got=list(map(float,r.stdout.splitlines()))
                assert all(v.is_integer() for v in got) and got==want
                count+=len(want)
            for j in bad:
                (d/"tempo-probe.json").write_text(json.dumps(j))
                r=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=60)
                assert r.returncode!=0 and not r.stdout
    print(f"PASS NEX mapped tempo: {count} exact boundaries, fourteen refusals")
if __name__=="__main__": main()
