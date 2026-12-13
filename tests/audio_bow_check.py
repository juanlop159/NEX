"""Independent full-state Coulomb projection and work balance oracle."""
import argparse,json,math,pathlib,random,subprocess,tempfile
from audio_network_check import model,ints,H
ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/'tests/audio_bow_probe.nex'
def trace(job):
    n,s,energy,step=model(job)
    node=job['node']; count=job['steps']
    assert type(node) is int and 0<=node<n and type(count) is int and 2<=count<=1024
    rows=job['bow']; assert isinstance(rows,list) and 1<=len(rows)<=32
    controls=[]
    for row in rows:
        ints(row,4); d,v,normal,mu=row
        assert 1<=d<=count and abs(v)<=5000000 and 0<=normal<=50000 and 0<=mu<=20000
        controls.extend([(v*1e-6,normal*mu/10000000)]*d)
    assert len(controls)==count
    unit=[float(i==node) for i in range(n)]
    response,_=step([0.]*(2*n),unit)
    alpha=response[n+node]/2
    initial=energy(s); work=heat=loss=0.; out=[]
    for vb,cap in controls:
        free,_=step(s); u0=(s[n+node]+free[n+node])/2
        # Independently determine regime from the two saturated velocities.
        if cap==0: f,stick=0.,0
        elif vb>u0+alpha*cap: f,stick=cap,0
        elif vb<u0-alpha*cap: f,stick=-cap,0
        else: f,stick=(vb-u0)/alpha,1
        t,d=step(s,[f*x for x in unit]); slip=vb-(s[n+node]+t[n+node])/2
        w=H*f*vb; q=0. if stick else H*f*slip
        assert q>=-1e-20
        work+=w; heat+=q; loss+=d; e=energy(t)
        assert abs(e-initial-work+heat+loss)<=max(initial,abs(work),heat,loss,1e-20)*1e-9
        out.extend(t+[f,stick,w,q,slip,e,d]); s=t
    return out

def fixtures():
    base=dict(nodes=[[1200,440000,18000],[18000,390000,90000]],edges=[[0,1,850,7000]],initial=[0]*4,node=0,steps=64,bow=[[32,100000,1000,8000],[32,-100000,1000,8000]])
    good=[base,dict(base,bow=[[64,100000,0,8000]]),dict(base,bow=[[64,1000,50000,20000]]),dict(base,bow=[[64,0,1000,8000]]),dict(base,initial=[0,0,100000,0],bow=[[64,0,1000,8000]])]
    rng=random.Random(412)
    for n in range(2,9):
        good.append(dict(nodes=[[rng.randrange(500,20001),rng.randrange(100000,1100001),rng.randrange(100001)] for _ in range(n)],edges=[[i,i+1,500,1000] for i in range(n-1)],initial=[0]*(2*n),node=rng.randrange(n),steps=32,bow=[[16,100000,1000,8000],[16,-20000,3000,5000]]))
    bad=[dict(base,node=2),dict(base,bow=[]),dict(base,bow=[[63,0,0,0]]),dict(base,bow=[[65,0,0,0]]),dict(base,bow=[[64,5000001,0,0]]),dict(base,bow=[[64,0,-1,0]]),dict(base,bow=[[64,0,1,20001]])]
    return good,bad

def main():
    ap=argparse.ArgumentParser();ap.add_argument('nex',nargs='?',type=pathlib.Path);args=ap.parse_args()
    good,bad=fixtures(); expected=[trace(j) for j in good]
    assert 0 in expected[0][5::11] and 1 in expected[2][5::11]
    assert all(v==0 for i,v in enumerate(expected[1]) if i%11!=8)
    for j in bad:
        try: trace(j)
        except AssertionError: continue
        raise AssertionError('invalid bow admitted')
    print(f'PASS host bow: {len(good)} cases, {sum(j["steps"] for j in good)} steps, {len(bad)} refusals',flush=True)
    if args.nex is None:return
    exe=args.nex.resolve(strict=True);max_error=0.;steps=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for backend in ('run','interpret'):
            for j,want in zip(good,expected):
                (d/'bow-probe.json').write_text(json.dumps(j))
                p=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=180)
                assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-9) for a,b in zip(got,want))
                max_error=max(max_error,max(abs(a-b) for a,b in zip(got,want)));steps+=j['steps']
            for j in bad:
                (d/'bow-probe.json').write_text(json.dumps(j))
                p=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=180)
                assert p.returncode!=0 and not p.stdout
            print(f'PASS {backend}',flush=True)
    print(f'PASS NEX bow: {steps} steps, {2*len(bad)} refusals, max mixed-unit absolute error {max_error:.17g}')
if __name__=='__main__':main()
