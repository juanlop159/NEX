"""Host reproduction and optional native validation of experimental centered moments."""
import argparse,json,math,pathlib,random,tempfile
from neural_identity_correspondence_check import oracle

WEIGHTS=(.5,.75,1.25)

def moments(pred,target,tracks,f,w,h,weights):
    stride=w*h*3;k=len(tracks)//f
    frames=[[t*stride+3*tracks[i*f+t] for i in range(k) if tracks[i*f+t]>=0] for t in range(f)]
    gaps=[]
    for i in range(k):
        seen=[(t,t*stride+3*tracks[i*f+t]) for t in range(f) if tracks[i*f+t]>=0]
        gaps.extend((a,b) for (s,b),(t,a) in zip(seen,seen[1:]) if t-s>1)
    counts=[sum(map(len,frames)),len(gaps),sum(len(a)*(len(a)-1)//2 for a in frames)]
    m=[0.]*3;g=[0.]*len(pred);distinct=0.
    for i in range(k):
        prev=None
        for t in range(f):
            p=tracks[i*f+t]
            if p<0:continue
            base=t*stride+3*p
            for c in range(3):
                a=base+c;e=pred[a]-target[a]
                assert abs(pred[a])<=1e6 and abs(target[a])<=1e6 and abs(e)<=1e6
                m[0]+=e*e/(3*counts[0]);g[a]+=2*weights[0]*e/(3*counts[0])
                if prev is not None and t-prev[0]>1:
                    b=prev[1]+c;d=e-(pred[b]-target[b]);m[1]+=d*d/(3*counts[1]);q=2*weights[1]*d/(3*counts[1]);g[a]+=q;g[b]-=q
            prev=(t,base)
    den=3*counts[2]
    for offsets in frames:
        size=len(offsets)
        if size<2:continue
        for c in range(3):
            te=target[offsets[0]+c];ee=pred[offsets[0]+c]-te
            ev=[];tv=[];es=ts=0.
            for base in offsets:
                a=base+c;e=(pred[a]-target[a])-ee;t=target[a]-te
                ev.append(e);tv.append(t);es+=e;ts+=t
            assert max(tv)-min(tv)<=1e6
            em=es/size;tm=ts/size
            for base,e,t in zip(offsets,ev,tv):
                v=e-em;u=t-tm;m[2]+=size*v*v/den;distinct+=size*u*u/den;g[base+c]+=2*weights[2]*size*v/den
    return m,g,counts,distinct

def fixtures():
    rng=random.Random(61805)
    for idx in range(32):
        f,k=(64,32) if idx==0 else (rng.randint(3,18),rng.randint(2,16))
        w=h=8;n=f*w*h*3
        tracks=[-1]*(k*f)
        for t in range(f):
            pixels=rng.sample(range(w*h),k)
            for i,p in enumerate(pixels):
                if t in (0,2,f-1) or (t>2 and rng.random()<.7):tracks[i*f+t]=p
        if idx%4==0:
            target=[900000+(i%101-50)/64 for i in range(n)]
            pred=[v+(i%29-14)/128 for i,v in enumerate(target)]
        elif idx%4==1:
            target=[rng.uniform(-1,1) for _ in range(n)]
            pred=[v+rng.uniform(-.25,.25) for v in target]
        elif idx%4==2:
            target=[.25]*n;pred=[.25]*n
        else:
            target=[(i%31-15)/16 for i in range(n)];pred=[v+.125 for v in target]
        yield f,w,h,tracks,pred,target

def compare(got,want):
    assert got[2]==want[2]
    errors=[]
    for a,b in ((got[0],want[0]),(got[1],want[1]),([got[3]],[want[3]])):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            assert math.isfinite(x) and abs(x-y)<=1e-10*(1+abs(y)),(x,y)
            errors.append(abs(x-y))
    return len(errors),max(errors,default=0.)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('nex',type=pathlib.Path,nargs='?');a=p.parse_args()
    total=0;err=0.;cases=list(fixtures())
    for f,w,h,tracks,pred,target in cases:
        for weights in (WEIGHTS,(0.,0.,1.),(0.,1.,0.),(1.,0.,0.)):
            want=oracle(pred,target,tracks,f,w,h,weights)
            got=moments(pred,target,tracks,f,w,h,weights)
            n,e=compare(got,want);total+=n;err=max(err,e)
    print('HOST reproduction',len(cases)*4,'cases',total,'scalar comparisons',err,'max absolute error',flush=True)
    # Finite differences on nonconstant, moderate inputs, all three terms.
    f,w,h,tracks,pred,target=cases[1];m,g,_,_=moments(pred,target,tracks,f,w,h,WEIGHTS)
    def loss(x):return sum(a*b for a,b in zip(WEIGHTS,moments(x,target,tracks,f,w,h,WEIGHTS)[0]))
    active=sorted({(t*w*h+p)*3+c for i,p in enumerate(tracks) if p>=0 for t in [i%f] for c in range(3)})
    for i in active[:64]:
        x=pred.copy();y=pred.copy();x[i]+=1e-5;y[i]-=1e-5
        assert abs((loss(x)-loss(y))/2e-5-g[i])<1e-8
    print('HOST finite difference',min(len(active),64),'active gradient components',flush=True)
    if a.nex is None:return
    from film_test_io import run
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);path=d/'identity-fixture.json'
        for f,w,h,tracks,pred,target in cases[:8]:
            path.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=pred,target=target,tracks=tracks)))
            raw=path.read_bytes();want=oracle(pred,target,tracks,f,w,h,WEIGHTS);outputs=[]
            for route in ('run','interpret'):
                q=run(exe,route,'creator_identity_moments_check.nex',d,f,w,h,500,750,1250)
                assert q.returncode==0,q.stderr
                got=json.loads(q.stdout);assert got['schema']=='nex-identity-moments/1'
                fields=(got['metrics'],got['grad'],got['counts'],got['distinct'])
                compare(fields,want)
                ref=run(exe,route,'creator_identity_correspondence_check.nex',d,f,w,h,500,750,1250)
                assert ref.returncode==0,ref.stderr
                reference=json.loads(ref.stdout)
                assert reference['schema']=='nex-identity-correspondence/1'
                compare(fields,(reference['metrics'],reference['grad'],reference['counts'],reference['distinct']))
                assert path.read_bytes()==raw;outputs.append(got)
            assert outputs[0]==outputs[1]
        f,w,h,tracks,pred,target=cases[1]
        i=next((j%f*w*h+p)*3 for j,p in enumerate(tracks) if p>=0)
        j=(tracks[f])*3
        high_pred=pred.copy();high_target=target.copy()
        high_pred[i]=high_target[i]=1e7
        spread_pred=pred.copy();spread_target=target.copy()
        spread_pred[i]=spread_target[i]=900000.
        spread_pred[j]=spread_target[j]=-900000.
        duplicate=tracks.copy();duplicate[f]=duplicate[0]
        no_gap=tracks.copy()
        # Make exactly the first track continuously visible, without
        # introducing collisions with any of the other tracks.
        for t in range(f):
            if no_gap[t]<0:
                used={tracks[j*f+t] for j in range(1,len(tracks)//f)}
                no_gap[t]=next(p for p in range(w*h) if p not in used)
        assert all(p>=0 for p in no_gap[:f])
        for p,t,pts in ((high_pred,high_target,tracks),(spread_pred,spread_target,tracks),
                        (pred,target,duplicate),(pred,target,no_gap)):
            path.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=p,target=t,tracks=pts)))
            for route in ('run','interpret'):
                q=run(exe,route,'creator_identity_moments_check.nex',d,f,w,h,500,750,1250)
                assert q.returncode!=0
    print('PASS native experimental moments; independent oracle, route parity and domain refusal')

if __name__=='__main__':main()
