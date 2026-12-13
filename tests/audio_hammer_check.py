"""Regression fixtures for elastic hammer contact and diagnostic PCM."""
import argparse
import json
import math
import pathlib
import random
import struct
import subprocess
import tempfile
import wave
from audio_hammer_oracle import trace

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_hammer_probe.nex"
TOOL=ROOT/"tools/creator_hammer_audio.nex"

def fixtures():
    base=dict(nodes=[[1200,440000,18000],[18000,390000,90000]],edges=[[0,1,850,7000]],
              initial=[0]*4,hammer=[0,5000,1000000000,0],hammer_initial=[-10000,1000000],steps=128)
    good=[base,dict(base,hammer_initial=[-10000,-1000000]),
          dict(base,hammer_initial=[0,0]),
          dict(base,hammer_initial=[20000,0]),
          dict(base,hammer=[0,5000,1000000000,30000]),
          dict(base,nodes=[[1200,440000,0],[18000,390000,0]],edges=[[0,1,850,0]])]
    rng=random.Random(7126)
    for n in range(2,9):
        for trial in range(3):
            nodes=[[rng.randrange(500,20001),rng.randrange(100000,1100001),rng.randrange(100001)] for _ in range(n)]
            edges=[[i,j,rng.randrange(1,2001),rng.randrange(30001)] for i in range(n) for j in range(i+1,n) if rng.random()<.5]
            good.append(dict(nodes=nodes,edges=edges,initial=[0]*(2*n),
              hammer=[rng.randrange(n),rng.randrange(500,10001),rng.randrange(1000000,10000000001),rng.randrange(20001)],
              hammer_initial=[-rng.randrange(20001),rng.randrange(200000,1000001)],steps=64))
    bad=[dict(base,hammer=x) for x in ([2,5000,1000000000,0],[0,99,1000000000,0],
        [0,5000,999999,0],[0,5000,10000000001,0],[0,5000,1000000000,-1],
        [0,5000,1000000000,1.5],[0,100000,1000000000,0])]
    bad[-1]=dict(bad[-1],hammer_initial=[0,5000000])
    bad.extend([dict(base,hammer_initial=[1000001,0]),dict(base,hammer_initial=[0,5000001])])
    return base,good,bad

def pcm_reference(job,values):
    n=len(job["nodes"]); count=job["samples"]; width=2*n+5
    s=[v*1e-6 for v in job["initial"][n:]]
    ramp=max(1,(count-1)//2); out=[]
    for i in range(count):
        fade=min(1,i/min(96,ramp),(count-1-i)/min(480,ramp))
        for weights in job["observation_q15"]:
            out.append(sum(v*w/32767 for v,w in zip(s,weights))*fade)
        s=values[i*width+n:i*width+2*n]
    peak=max(.95,max(map(abs,out)))
    return [v*.95/peak for v in out]

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); args=ap.parse_args()
    base,good,bad=fixtures()
    expected=[trace(j,j["steps"])[0] for j in good]
    width=9
    assert max(expected[0][6::width])>0
    assert all(v==0 for v in expected[1][6::width])
    assert all(v==0 for v in expected[2])
    assert all(v==0 for v in expected[5][8::width])
    for j in bad:
        try: trace(j,j["steps"])
        except AssertionError: continue
        raise AssertionError("invalid hammer admitted")
    print(f"PASS host hammer: {len(good)} trajectories, {sum(j['steps'] for j in good)} steps, {len(bad)} refusals")
    if args.nex is None: return
    exe=args.nex.resolve(strict=True)
    max_abs=0.; wavs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        audio=dict(base,samples=2400,observation_q15=[[32767,0],[0,32767]])
        del audio["steps"]
        values,report=trace(audio,2400); pcm=pcm_reference(audio,values)
        for backend in ("run","interpret"):
            for j,want in zip(good,expected):
                (d/"hammer-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines())); assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-9) for a,b in zip(got,want))
                max_abs=max(max_abs,max(abs(a-b) for a,b in zip(got,want)))
            for j in bad:
                (d/"hammer-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode!=0 and not p.stdout
            path=d/"hammer.wav"; path.unlink(missing_ok=True)
            (d/"hammer-audio.json").write_text(json.dumps(audio))
            p=run(backend,TOOL,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-hammer-audio/1",sample_rate=48000,samples_per_channel=2400,nodes=2)
            p=run(backend,TOOL,0); assert p.returncode==0,p.stderr
            lines=p.stdout.splitlines(); assert len(lines)==2 and json.loads(lines[1])==manifest
            got=json.loads(lines[0])
            keys=("initial_j","final_j","loss_j","peak_force_n","impulse_ns","active_steps","hammer_final_velocity_m_s")
            assert all(math.isclose(got[k],v,abs_tol=1e-10,rel_tol=1e-9) for k,v in zip(keys,report))
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                raw=w.readframes(2400); assert any(raw); wavs.append(raw)
                assert len(raw)==4*audio["samples"]
                assert all(abs(v[0]-x*32767)<=1.01 for v,x in zip(struct.iter_unpack("<h",raw),pcm))
            for invalid in (dict(audio,samples=96001),dict(audio,observation_q15=[[32767,32767],[0,0]])):
                path.unlink(missing_ok=True); (d/"hammer-audio.json").write_text(json.dumps(invalid))
                p=run(backend,TOOL,0); assert p.returncode!=0 and not path.exists()
        assert wavs[0]==wavs[1]
    print(f"PASS NEX hammer: {2*sum(j['steps'] for j in good)} trajectory steps, {2*len(bad)} refusals, max absolute state/force/energy difference {max_abs:.3g}, exact hosted PCM parity")

if __name__=="__main__": main()
