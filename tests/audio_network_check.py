"""Independent full-state midpoint oracle for a small passive graph."""
import argparse
import json
import math
import pathlib
import random
import subprocess
import tempfile
import wave

ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/"tests/audio_network_probe.nex"
TOOL=ROOT/"tools/creator_network_audio.nex"
H=1/48000

def ints(row,size):
    assert isinstance(row,list) and len(row)==size and all(type(v) is int for v in row)

def solve(a,b):
    n=len(b)
    a=[list(row)+[v] for row,v in zip(a,b)]
    for i in range(n):
        p=max(range(i,n),key=lambda j:abs(a[j][i]))
        a[i],a[p]=a[p],a[i]
        pivot=a[i][i]; assert pivot
        a[i]=[x/pivot for x in a[i]]
        for j in range(n):
            if j!=i:
                f=a[j][i]
                a[j]=[x-f*y for x,y in zip(a[j],a[i])]
    return [row[-1] for row in a]

def model(job):
    nodes,edges=job["nodes"],job["edges"]
    assert isinstance(nodes,list) and isinstance(edges,list)
    n=len(nodes)
    assert 2<=n<=8 and len(edges)<=n*(n-1)//2
    m=[]; k0=[]; c0=[]
    for row in nodes:
        ints(row,3)
        a,f,d=row
        assert 10<=a<=10000000 and 20000<=f<=8000000 and 0<=d<=100000000
        m.append(a*1e-6); k0.append(m[-1]*(math.tau*f/1000)**2); c0.append(d*1e-6)
    k=[[k0[i] if i==j else 0. for j in range(n)] for i in range(n)]
    c=[[c0[i] if i==j else 0. for j in range(n)] for i in range(n)]
    seen=set()
    for row in edges:
        ints(row,4)
        i,j,s,d=row
        assert 0<=i<j<n and (i,j) not in seen
        assert 0<=s<=10000000 and 0<=d<=100000000 and (s or d)
        seen.add((i,j)); d*=1e-6
        for u,v,sign in ((i,i,1),(j,j,1),(i,j,-1),(j,i,-1)):
            k[u][v]+=sign*s; c[u][v]+=sign*d
    assert all(sum(map(abs,k[i]))/m[i]<=(math.tau*12000)**2 for i in range(n))
    f=[[float(j==i+n) for j in range(2*n)] for i in range(n)]
    f.extend([[-x/m[i] for x in k[i]+c[i]] for i in range(n)])
    a=[[(i==j)-H*v/2 for j,v in enumerate(row)] for i,row in enumerate(f)]
    raw=job["initial"]; ints(raw,2*n)
    assert all(abs(v)<=1000000 for v in raw)
    state=[v*1e-9 for v in raw[:n]]+[v*1e-6 for v in raw[n:]]
    def energy(s):
        return (sum(m[i]*s[n+i]**2+k0[i]*s[i]**2 for i in range(n))+
                sum(k*(s[i]-s[j])**2 for i,j,k,d in edges))/2
    def step(s,force=None):
        if force is None: force=[0.]*n
        assert len(force)==n
        t=solve(a,[s[i]+H*sum(v*x for v,x in zip(row,s))/2+
                   (H*force[i-n]/m[i-n] if i>=n else 0.)
                   for i,row in enumerate(f)])
        u=[(s[n+i]+t[n+i])/2 for i in range(n)]
        loss=H*(sum(c0[i]*u[i]**2 for i in range(n))+
                sum(d*1e-6*(u[i]-u[j])**2 for i,j,k,d in edges))
        return t,loss
    return n,state,energy,step

def trace(job):
    n,s,energy,step=model(job)
    count=job["steps"]; assert type(count) is int and 1<=count<=1024
    out=[]; initial=energy(s)
    for _ in range(count):
        t,loss=step(s); e=energy(t)
        assert loss>=0 and abs(e-energy(s)+loss)<=max(initial,1e-30)*1e-10
        out.extend(t+[e,loss]); s=t
    return out

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path)
    args=ap.parse_args()
    base=dict(nodes=[[1200,440000,18000],[1200,441000,18000],[18000,390000,90000],[24000,630000,110000]],
              edges=[[0,2,850,7000],[1,2,850,7000],[2,3,1200,10000]],
              initial=[0,0,0,0,150000,0,0,0],steps=128)
    free=dict(base,edges=[])
    isolated=trace(free)
    assert all(isolated[i]==0 for i in range(len(isolated)) if i%10 in (1,2,3,5,6,7))
    coupled=trace(base)
    assert max(abs(coupled[i]) for i in range(5,len(coupled),10))>0
    lossless=dict(base,nodes=[[m,f,0] for m,f,d in base["nodes"]],
                  edges=[[i,j,k,0] for i,j,k,d in base["edges"]])
    assert all(v==0 for v in trace(lossless)[9::10])
    rng=random.Random(78642)
    good=[base,free,lossless]
    for n in range(2,9):
        for trial in range(4):
            nodes=[[rng.randrange(500,20001),rng.randrange(100000,1100001),rng.randrange(100001)] for _ in range(n)]
            edges=[[i,j,rng.randrange(1,2001),rng.randrange(30001)] for i in range(n) for j in range(i+1,n) if rng.random()<.5]
            good.append(dict(nodes=nodes,edges=edges,initial=[rng.randrange(-10000,10001) for _ in range(2*n)],steps=32))
    bad=[dict(base,edges=[[0,0,1,0]]),dict(base,edges=[[2,0,1,0]]),
         dict(base,edges=[[0,4,1,0]]),dict(base,edges=[[0,1,0,0]]),
         dict(base,edges=[[0,1,-1,0]]),dict(base,edges=[[0,1,1,-1]]),
         dict(base,edges=[[0,1,1,0],[0,1,2,0]]),dict(base,initial=[0]*7),
         dict(base,steps=0),dict(base,steps=1025),dict(base,nodes=[[1,440000,0]]*4),
         dict(base,nodes=[[10,8000000,0]]*4,edges=[[0,1,10000000,0]])]
    expected=[trace(j) for j in good]
    for j in bad:
        try: trace(j)
        except AssertionError: continue
        raise AssertionError("invalid network admitted")
    print(f"PASS host network: {len(good)} trajectories, {sum(j['steps'] for j in good)} steps, {len(bad)} refusals")
    if args.nex is None: return
    exe=args.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=180)
        audio=dict(base,samples=2400,observation_q15=[[0,0,24576,8191],[0,0,8191,24576]])
        del audio["steps"]
        wavs=[]
        for backend in ("run","interpret"):
            for j,want in zip(good,expected):
                (d/"network-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()))
                assert len(got)==len(want)
                assert all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12) for a,b in zip(got,want))
            for j in bad:
                (d/"network-probe.json").write_text(json.dumps(j))
                p=run(backend,PROBE); assert p.returncode!=0 and not p.stdout
            (d/"network-audio.json").write_text(json.dumps(audio))
            path=d/"network.wav"
            if path.exists(): path.unlink()
            p=run(backend,TOOL,-1); assert p.returncode==0,p.stderr
            manifest=json.loads(p.stdout); assert not path.exists()
            assert manifest==dict(schema="nex-network-audio/1",sample_rate=48000,samples_per_channel=2400,nodes=4,edges=3)
            p=run(backend,TOOL,0); assert p.returncode==0,p.stderr
            assert json.loads(p.stdout)==manifest
            with wave.open(str(path),"rb") as w:
                assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes())==(2,2,48000,2400)
                raw=w.readframes(2400); assert any(raw); wavs.append(raw)
            for invalid in (dict(audio,observation_q15=[[32767]*4,[0]*4]),dict(audio,samples=480001),dict(audio,observation_q15=[[0]*4])):
                path.unlink(missing_ok=True)
                (d/"network-audio.json").write_text(json.dumps(invalid))
                p=run(backend,TOOL,0); assert p.returncode!=0 and not path.exists()
        assert wavs[0]==wavs[1]
        print("PASS NEX network state/energy parity and exact hosted WAV route equality")
if __name__=="__main__": main()
