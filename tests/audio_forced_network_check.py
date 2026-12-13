"""Independent driven midpoint oracle, discrete impulse and work balance."""
import argparse
import json
import math
import pathlib
import random
import subprocess
import tempfile
import wave
from audio_network_check import model,ints,H

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_forced_network_probe.nex"
TOOL=ROOT/"tools/creator_forced_network.nex"

def prepare(job,count):
    n,s,energy,step=model(job)
    assert type(count) is int and 2<=count<=480000
    events=job["pulses"]
    assert isinstance(events,list) and len(events)<=32
    rows=[]; bound=0; budget=0
    for row in events:
        ints(row,4)
        start,d,node,j=row
        assert 0<=start and 2<=d<=4800 and start+d<=count
        assert 0<=node<n and 0<abs(j)<=10000
        shape=[math.sin(math.pi*(k+.5)/d) for k in range(d)]
        peak=j*1e-6/H/math.fsum(shape)
        rows.append((start,node,[peak*v for v in shape]))
        bound+=abs(peak); budget+=d
    assert bound<=1000 and budget<=150000
    def force(i):
        out=[0.]*n
        for start,node,shape in rows:
            if 0<=i-start<len(shape): out[node]+=shape[i-start]
        return out
    return n,s,energy,step,force

def trace(job,count):
    n,s,energy,step,force=prepare(job,count)
    initial=energy(s); work=loss=0.; totals=[0.]*n; out=[]
    for i in range(count):
        f=force(i); t,d=step(s,f)
        w=math.fsum(v*(t[j]-s[j]) for j,v in enumerate(f))
        work+=w; loss+=d
        for j,v in enumerate(f): totals[j]+=v*H
        e=energy(t)
        assert d>=0 and abs(e-initial-work+loss)<=max(initial,abs(work),loss,1e-30)*1e-9
        out.extend(f+t+[e,d,w]); s=t
    for j,v in enumerate(totals):
        expected=math.fsum(row[3]*1e-6 for row in job["pulses"] if row[2]==j)
        assert math.isclose(v,expected,abs_tol=1e-14,rel_tol=1e-12)
    return out,[initial,energy(s),work,loss]

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path)
    args=ap.parse_args()
    base=dict(nodes=[[1200,440000,18000],[18000,390000,90000]],edges=[[0,1,850,7000]],
              initial=[0,0,0,0],pulses=[[0,12,0,300],[8,20,1,-40]],steps=64)
    good=[base,dict(base,pulses=[]),dict(base,pulses=[[62,2,0,1]]),
          dict(base,nodes=[[1200,440000,0],[18000,390000,0]],edges=[[0,1,850,0]])]
    rng=random.Random(971)
    for n in range(2,9):
        for _ in range(3):
            good.append(dict(nodes=[[rng.randrange(500,20001),rng.randrange(100000,1100001),rng.randrange(100001)] for i in range(n)],
                edges=[[i,j,rng.randrange(1,2001),rng.randrange(30001)] for i in range(n) for j in range(i+1,n) if rng.random()<.5],
                initial=[rng.randrange(-10000,10001) for i in range(2*n)],steps=64,
                pulses=[[rng.randrange(32),rng.randrange(2,33),rng.randrange(n),rng.choice([-100,100])] for i in range(3)]))
    bad=[dict(base,pulses=[row]) for row in ([-1,2,0,1],[0,1,0,1],[63,2,0,1],[0,2,2,1],[0,2,0,0],[0,2,0,10001],[0,2,0,1.5])]
    bad.append(dict(base,pulses=[[0,2,0,10000]]*32))
    bad.append(dict(base,pulses=[[0,2,0,1]]*33))
    expected=[trace(j,j["steps"])[0] for j in good]
    assert all(v==0 for v in expected[1])
    assert any(v!=0 for v in expected[0])
    for j in bad:
        try: trace(j,j["steps"])
        except AssertionError: continue
        raise AssertionError("invalid pulse admitted")
    print(f"PASS host forced network: {len(good)} trajectories, {sum(j['steps'] for j in good)} steps, {len(bad)} refusals")
    if args.nex is None: return
    exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); wavs=[]
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        for backend in ("run","interpret"):
            for j,want in zip(good,expected):
                (d/"forced-network-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()))
                assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-9) for a,b in zip(got,want))
            for j in bad:
                (d/"forced-network-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode!=0 and not p.stdout
            audio=dict(base,samples=2400,observation_q15=[[32767,0],[0,32767]])
            del audio["steps"]
            path=d/"forced-network.wav"; path.unlink(missing_ok=True)
            (d/"forced-network.json").write_text(json.dumps(audio))
            p=run(backend,TOOL,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-forced-network/1",sample_rate=48000,samples_per_channel=2400,pulse_count=2)
            p=run(backend,TOOL,0); assert p.returncode==0,p.stderr
            lines=p.stdout.splitlines(); assert len(lines)==2 and json.loads(lines[1])==manifest
            report=json.loads(lines[0]); _,want=trace(audio,2400)
            assert all(math.isclose(report[k],v,abs_tol=1e-12,rel_tol=1e-9)
                       for k,v in zip(("initial_j","final_j","work_j","loss_j"),want))
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                raw=w.readframes(2400); assert any(raw); wavs.append(raw)
        assert wavs[0]==wavs[1]
    print("PASS forced NEX state/energy parity and exact hosted WAV route equality")

if __name__=="__main__": main()
