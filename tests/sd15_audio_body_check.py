"""Body impulse and linearity gate, including high-Q and stereo exchange."""
import argparse,json,math,pathlib,random,subprocess,tempfile
from sd15_audio_body import plan,apply,impulse
ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_body_probe.nex"
def refuse(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid body plan accepted")
def convolution(dry,modes):
    return [dry[2*i+ch]+sum(impulse(m,k)*dry[2*(i-k)+(ch^m[3])]
                             for m in modes for k in range(1,i+1))
            for i in range(len(dry)//2) for ch in (0,1)]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); a=ap.parse_args()
    rng=random.Random(715)
    fixtures=[]
    for mode in ([20000,10000,16384,0],[21600000,10,-8192,1],[440000,120,12000,1]):
        dry=[1.,0.]+[0.]*126
        fixtures.append((dry,[mode]))
        got=apply(dry,[mode]); assert got[:2]==dry[:2]
        assert all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(got,convolution(dry,[mode])))
        r=math.exp(-math.log(1000)/(48*mode[1]))
        assert math.isclose(r**(48*mode[1]),.001,rel_tol=1e-10)
    for _ in range(16):
        dry=[rng.randint(-16,16)/16 for i in range(64)]
        modes=[[rng.randint(20000,21600000),rng.randint(10,10000),rng.randint(1,8192),rng.randint(0,1)],
               [rng.randint(20000,21600000),rng.randint(10,10000),-8192,rng.randint(0,1)]]
        want=convolution(dry,modes); got=apply(dry,modes)
        assert all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(got,want))
        assert max(map(abs,got))<=max(map(abs,dry))*(1+sum(abs(m[2])/32767 for m in modes))+1e-12
        fixtures.append((dry,modes))
    invalid=[[],[[19999,100,100,0]],[[21600001,100,100,0]],[[440000,9,100,0]],
             [[440000,10001,100,0]],[[440000,100,0,0]],[[440000,100,16385,0]],
             [[440000,100,100,2]],[[440000,100,16384,0]]*2,[[440000,100,100,0]]*9]
    for modes in invalid: refuse(lambda:plan(32,modes))
    refuse(lambda:plan(480000,[[440000,100,100,0]]*8))
    refuse(lambda:plan(32,[[440000,100,True,0]]))
    print("PASS body oracle: 19 convolution cases, 12 refusals",flush=True)
    if not a.nex: return
    exe=a.nex.resolve(strict=True)
    count=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for backend in ("run","interpret"):
            for dry,modes in fixtures:
                (d/"body-probe.json").write_text(json.dumps(dict(dry=dry,modes=modes)))
                r=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=60)
                assert r.returncode==0,(backend,r.stderr)
                values=list(map(float,r.stdout.splitlines())); p=plan(len(dry)//2,modes)
                assert values[:3]==[p["audio_body_modes"],p["audio_body_max_t60_ms"],p["audio_body_sample_pairs"]]
                want=convolution(dry,modes); assert len(values[3:])==len(want)
                assert all(math.isclose(x,y,abs_tol=1e-10,rel_tol=1e-10) for x,y in zip(values[3:],want))
                count+=len(want)
            for modes in invalid:
                (d/"body-probe.json").write_text(json.dumps(dict(dry=[1.,0.]*32,modes=modes)))
                r=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=60)
                assert r.returncode!=0 and not r.stdout
    print(f"PASS NEX body: 38 fixtures, {count} values, 20 refusals")
if __name__=="__main__": main()
