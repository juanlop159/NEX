"""Independent elastoplastic bow contact oracle with explicit energy terms."""
import argparse,json,math,pathlib,subprocess,tempfile
from audio_network_check import model,ints,H
from audio_bow_check import fixtures as bow_fixtures
ROOT=pathlib.Path(__file__).resolve().parents[1]
PROBE=ROOT/'tests/audio_bow_bristle_probe.nex'
def trace(job):
    n,s,energy,step=model(job)
    node=job['node'];count=job['steps'];k=job['bristle_N_m']
    assert type(k) is int and 100<=k<=10000000
    assert type(node) is int and 0<=node<n and type(count) is int and 2<=count<=1024
    assert energy(s)<=.05
    rows=job['bow'];assert isinstance(rows,list) and 1<=len(rows)<=32
    controls=[]
    for row in rows:
        ints(row,4);d,v,normal,mu=row
        assert 1<=d<=count and abs(v)<=5000000 and 0<=normal<=50000 and 0<=mu<=20000
        controls.extend([(v*1e-6,normal*mu/10000000)]*d)
    assert len(controls)==count
    unit=[float(i==node) for i in range(n)]
    response,_=step([0.]*(2*n),unit)
    initial=energy(s);z=work=loss=plastic=numerical=0.;out=[]
    for vb,cap in controls:
        free,_=step(s)
        def residual(f):
            u=(s[n+node]+free[n+node]+f*response[n+node])/2
            return f/k-z-H*(vb-u)
        if cap==0:f,stick=0.,0
        elif residual(cap)<0:f,stick=cap,0
        elif residual(-cap)>0:f,stick=-cap,0
        else:
            lo,hi=-cap,cap
            for _ in range(60):
                mid=(lo+hi)/2
                if residual(mid)<0:lo=mid
                else:hi=mid
            f,stick=(lo+hi)/2,1
        t,d=step(s,[f*x for x in unit]);nz=f/k;dz=nz-z
        u=(s[n+node]+t[n+node])/2
        w=H*f*vb;q=0. if stick else f*(H*(vb-u)-dz);num=k*dz**2/2
        assert q>=-1e-18 and num>=0
        work+=w;loss+=d;plastic+=q;numerical+=num
        e=energy(t)+k*nz**2/2
        assert abs(e-initial-work+loss+plastic+numerical)<=max(initial,abs(work),loss,plastic,numerical,1e-20)*1e-9
        out.extend(t+[nz,f,stick,w,q,num,e,d]);s=t;z=nz
    return out

def fixtures():
    good,bad=bow_fixtures();base=good[0]
    good=[dict(j,bristle_N_m=[1000,100000,10000000][i%3]) for i,j in enumerate(good)]
    good.extend([dict(base,bristle_N_m=100000,bow=[[16,100000,1000,8000],[16,100000,0,8000],[32,-100000,2000,5000]]),dict(base,bristle_N_m=100000),dict(base,bristle_N_m=10000000)])
    bad=[dict(j,bristle_N_m=1000) for j in bad]+[dict(base,bristle_N_m=k) for k in (99,10000001,100.5)]
    return good,bad

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',nargs='?',type=pathlib.Path);args=ap.parse_args()
    good,bad=fixtures();expected=[trace(j) for j in good]
    assert any(v>0 for v in expected[-1][8::12])
    assert all(v==0 for v in expected[1])
    for j in bad:
        try:trace(j)
        except AssertionError:continue
        raise AssertionError('invalid bristle job admitted')
    print(f'PASS host bristle: {len(good)} cases, {sum(j["steps"] for j in good)} steps, {len(bad)} refusals',flush=True)
    if args.nex is None:return
    exe=args.nex.resolve(strict=True);error=0.;steps=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for backend in ('run','interpret'):
            for j,want in zip(good,expected):
                (d/'bow-bristle-probe.json').write_text(json.dumps(j))
                p=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=180)
                assert p.returncode==0,p.stderr
                got=list(map(float,p.stdout.splitlines()));assert len(got)==len(want)
                assert all(math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-9) for a,b in zip(got,want))
                error=max(error,max(abs(a-b) for a,b in zip(got,want)));steps+=j['steps']
            for j in bad:
                (d/'bow-bristle-probe.json').write_text(json.dumps(j))
                p=subprocess.run([str(exe),backend,str(PROBE)],cwd=d,capture_output=True,text=True,timeout=180)
                assert p.returncode!=0 and not p.stdout
            print(f'PASS {backend}',flush=True)
    print(f'PASS NEX bristle: {steps} steps, {2*len(bad)} refusals, max mixed-unit absolute error {error:.17g}')
if __name__=='__main__':main()
