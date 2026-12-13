"""Independent full-state midpoint oracle for passive two-mode dynamics."""
import argparse
import json
import math
import pathlib
import random
import subprocess
import tempfile
import wave

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_coupled_probe.nex"
TOOL=ROOT/"tools/creator_coupled_audio.nex"
H=1/48000

def solve(a,b):
    a=[list(row)+[v] for row,v in zip(a,b)]
    for i in range(4):
        k=max(range(i,4),key=lambda j:abs(a[j][i]))
        a[i],a[k]=a[k],a[i]
        pivot=a[i][i]
        assert pivot
        a[i]=[x/pivot for x in a[i]]
        for j in range(4):
            if j!=i:
                f=a[j][i]
                a[j]=[x-f*y for x,y in zip(a[j],a[i])]
    return [row[-1] for row in a]

def model(spec):
    assert isinstance(spec,list) and len(spec)==8 and all(type(v) is int for v in spec)
    m,n,f,g,k,c,d,b=spec
    assert 10<=m<=10000000 and 10<=n<=10000000
    assert 20000<=f<=8000000 and 20000<=g<=8000000
    assert 0<=k<=10000000 and all(0<=v<=100000000 for v in (c,d,b))
    m,n=m*1e-6,n*1e-6
    c,d,b=c*1e-6,d*1e-6,b*1e-6
    kx=m*(math.tau*f/1000)**2; ky=n*(math.tau*g/1000)**2
    assert max((kx+2*k)/m,(ky+2*k)/n)<=(math.tau*12000)**2
    A=[[0,0,1,0],[0,0,0,1],
       [-(kx+k)/m,k/m,-(c+b)/m,b/m],
       [k/n,-(ky+k)/n,b/n,-(d+b)/n]]
    L=[[(i==j)-H*v/2 for j,v in enumerate(row)] for i,row in enumerate(A)]
    def energy(s):
        x,y,u,v=s
        return (m*u*u+n*v*v+kx*x*x+ky*y*y+k*(x-y)**2)/2
    def step(s):
        t=solve(L,[s[i]+H*sum(v*x for v,x in zip(row,s))/2 for i,row in enumerate(A)])
        u=(s[2]+t[2])/2; v=(s[3]+t[3])/2
        return t,H*(c*u*u+d*v*v+b*(u-v)**2)
    return energy,step

def trace(job):
    energy,step=model(job["spec"])
    raw=job["initial"]
    assert len(raw)==4 and all(type(v) is int and abs(v)<=1000000 for v in raw)
    s=[raw[0]*1e-9,raw[1]*1e-9,raw[2]*1e-6,raw[3]*1e-6]
    count=job["steps"]
    assert type(count) is int and 1<=count<=4096
    out=[]; initial=energy(s)
    for _ in range(count):
        t,loss=step(s)
        e=energy(t)
        assert loss>=0
        assert abs(e-energy(s)+loss)<=max(initial,1e-30)*1e-10
        out.extend(t+[e,loss]); s=t
    return out

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path)
    args=ap.parse_args()
    base=[1200,18000,440000,390000,850,18000,90000,7000]
    make=lambda s:dict(spec=s,initial=[0,0,150000,0],steps=256)
    isolated=base.copy(); isolated[4]=isolated[7]=0
    conservative=base.copy(); conservative[5:]=[0,0,0]
    coupled=trace(make(base))
    assert max(abs(coupled[i]) for i in range(3,len(coupled),6))>0
    independent=trace(make(isolated)); lossless=trace(make(conservative))
    assert all(independent[i]==0 for i in range(3,len(independent),6))
    assert all(lossless[i]==0 for i in range(5,len(lossless),6))
    rng=random.Random(8634)
    good=[make(base),make(isolated),make(conservative)]
    for _ in range(24):
        good.append(dict(spec=[rng.randrange(500,20001),rng.randrange(500,20001),
            rng.randrange(100000,1100001),rng.randrange(100000,1100001),
            rng.randrange(2001),rng.randrange(100001),rng.randrange(100001),rng.randrange(30001)],
            initial=[rng.randrange(-10000,10001) for _ in range(4)],steps=64))
    bad=[]
    for i,v in [(0,0),(1,9),(2,19999),(3,8000001),(4,-1),(4,10000001),(5,-1),(6,100000001),(7,-1)]:
        row=base.copy(); row[i]=v; bad.append(make(row))
    bad.append(dict(make(base),steps=0))
    bad.append(dict(make(base),initial=[1000001,0,0,0]))
    bad.append(make([10,10,8000000,8000000,10000000,0,0,0]))
    expected=[trace(j) for j in good]
    for j in bad:
        try: trace(j)
        except AssertionError: continue
        raise AssertionError("invalid coupled job admitted")
    print(f"PASS host coupled oracle: {len(good)} trajectories, {sum(j['steps'] for j in good)} steps, {len(bad)} refusals")
    if args.nex is None: return
    exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,
                                  capture_output=True,text=True,timeout=180)
        wavs=[]
        for backend in ("run","interpret"):
            for j,want in zip(good,expected):
                (d/"coupled-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()))
                assert len(got)==len(want)
                assert all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12) for a,b in zip(got,want))
            for j in bad:
                (d/"coupled-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode!=0 and not p.stdout
            audio=dict(spec=base,initial=[0,0,150000,0],samples=2400,gain_q15=24576)
            (d/"coupled-audio.json").write_text(json.dumps(audio))
            path=d/"coupled.wav"
            if path.exists(): path.unlink()
            p=run(backend,TOOL,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-coupled-audio/1",sample_rate=48000,samples_per_channel=2400,gain_q15=24576)
            p=run(backend,TOOL,0); assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                raw=w.readframes(2400); assert any(raw); wavs.append(raw)
        assert wavs[0]==wavs[1]
        print(f"PASS coupled NEX parity: {2*sum(j['steps'] for j in good)} state steps, {2*len(bad)} refusals, exact hosted PCM route equality")
if __name__=="__main__": main()
