"""Independent exhaustive cut and incoming audio-gain oracle for splice.nex."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

PROGRAM=Path(__file__).resolve().parents[1]/'tools/acting/splice.nex'
ENGINES=('run','interpret')


def reference(a,b):
    # Every possible 3 + 3 frame join in chronological order. Compute the
    # five adjacent yaw increments at once, including the step across the cut.
    i,j=np.ogrid[40:len(a)-7,8:len(b)-39]
    tail=a[i[...,None]+np.arange(-3,0)]
    head=b[j[...,None]+np.arange(3)]
    yaw=np.concatenate(np.broadcast_arrays(tail[...,0],head[...,0]),axis=-1)
    speeds=np.diff(yaw,axis=-1)
    left,bridge,right=speeds[...,1:4].transpose(2,0,1)
    acc=np.abs(np.diff(speeds,axis=-1))
    eligible=np.all(speeds>0,axis=-1)|np.all(speeds<0,axis=-1)
    eligible&=(np.minimum(abs(left),abs(right))>=.4)&(abs(bridge)<=3)
    eligible&=(acc[...,0]<=.65)&(acc[...,3]<=.65)&(abs(right-left)<=.65)
    eligible&=(abs((bridge-left)+(bridge-right))<=.96)
    for block in (tail,head):
        eligible&=np.all(block[...,3]<=.08,axis=-1)
        eligible&=abs(block[...,0,1]-block[...,2,1])<=4
    differences=np.abs(tail[...,-1,:]-head[...,0,:])
    changes=differences[...,[1,2,4,5]]
    eligible&=np.all(changes<=[3,3,.55,.2],axis=-1)
    count=np.count_nonzero(eligible)
    if not count:
        return np.array([0,0,0,1000.])
    centre=abs(i/len(a)-.55)+abs(j/len(b)-.43)
    cost=2*acc[...,1:3].sum(axis=-1)+changes@np.array([.30,.22,.45,1.])
    cost+=1.5*centre+.9*(tail[...,-1,3]+head[...,0,3])
    x,y=np.unravel_index(np.argmin(np.where(eligible,cost,np.inf)),cost.shape)
    return np.array([i[x,0],j[0,y],count,cost[x,y]])


def isolated(n,m,i,j):
    # Only one moving triplet per shot. All other frames hold the endpoint.
    a=np.zeros((n,6))
    b=np.zeros((m,6))
    a[:,0]=np.clip(np.arange(n)-i,-3,-1)
    b[:,0]=np.clip(np.arange(m)-j,0,2)
    return a,b


def sweep(n,phase):
    t=np.arange(n)
    yaw=13*np.sin(.096*t+phase)
    return np.column_stack((yaw,.4*yaw+np.cos(.03*t),1.2*np.sin(.11*t),
                            .05+(.7*(t%41<4)),.28*np.sin(.082*t),.08*np.cos(.13*t)))


def cases():
    for n,m in [(160,160),(160,280),(280,160),(280,280)]:
        yield 'turns-%s-%s'%(n,m),sweep(n,.1),sweep(m,-.33),True
    for i,j in [(40,8),(272,120),(39,8),(273,8),(40,7),(40,121)]:
        a,b=isolated(280,160,i,j)
        a[:,0]*=-1
        b[:,0]*=-1
        yield 'boundary-%s-%s'%(i,j),a,b,40<=i<=272 and 8<=j<=120
    # A late, smooth continuation beats the first plausible movement.
    a,b=isolated(160,160,88,69)
    b[18:21,0]=[.25,1.25,2.25]
    b[:18,0]=.25
    b[21:50,0]=2.25
    assert reference(a,b).tolist()[:3]==[88,69,2]
    yield 'two choices',a,b,True
    # Both cuts have exactly the same cost; keep the earlier exit.
    a,b=isolated(160,160,83,69)
    a[86:93,0]=[-3,-3,-3,-3,-3,-2,-1]
    assert reference(a,b).tolist()[:3]==[83,69,2]
    yield 'tie',a,b,True
    a,b=isolated(160,160,88,69)
    b[:,0]*=-1
    yield 'reversal',a,b,False
    yield 'static',a*0,b,False
    for name,side,tick,col,value in [
            ('early lid',0,85,3,.081),('late lid',1,71,3,.081),
            ('look away',0,85,1,-4.01),('saccade',1,69,1,3.01),
            ('elevation',0,87,2,-3.01),('brow',1,69,4,.551),
            ('mouth',1,69,5,-.201),('wrong direction',1,69,0,-1.1),
            ('jerk',0,85,0,-3.66),('speed',1,70,0,1.68)]:
        a,b=isolated(160,160,88,69)
        (a,b)[side][tick,col]=value
        yield name,a,b,False
    for gap in (0.,.5,1.25,1.5):
        a,b=isolated(160,160,88,69)
        b[:,0]+=gap-1
        yield 'gap-%s'%gap,a,b,gap==1.25


def malformed():
    a,b=isolated(160,280,88,170)
    left,right=a.tolist(),b.tolist()
    yield from ([],[left],[left,right,right],[left[:-1],right],[left,right+[right[-1]]],
                [left,[[]]+right[1:]],[left[:-1]+[[0]*7],right])
    for col,limit in enumerate((20,30,20,1,2,2)):
        for sign in (-1,1):
            bad=a.copy()
            # Include otherwise unused frames at the end of the first take.
            bad[-1,col]=sign*(limit+.01) if col!=3 else .5+.51*sign
            yield [bad.tolist(),right]


def unpack(raw):
    decision,gain=raw.splitlines()
    def values(x,n):
        assert x.startswith(b'[') and x.endswith(b']')
        a=np.array([float(v) for v in x[1:-1].split()])
        assert a.shape==(n,) and np.isfinite(a).all()
        return a
    return values(decision,4),values(gain,257)


def test(exe,work):
    def execute(data,invalid=False):
        # Keep the interpreter test compact while preserving fractional inputs.
        wire=[[[int(x) if int(x)==x else x for x in row] for row in take] for take in data]
        (work/'takes.json').write_text(json.dumps(wire,allow_nan=False,separators=(',',':')))
        results=[]
        for mode in ENGINES:
            p=subprocess.run([exe,mode,PROGRAM],cwd=work,capture_output=True,timeout=45)
            if invalid:
                assert p.returncode>0 and not p.stdout,(mode,p.returncode,p.stderr)
            else:
                assert p.returncode==0,(mode,p.stderr)
                results.append(unpack(p.stdout))
        if not invalid:
            for vm,interp in zip(*results,strict=True):
                np.testing.assert_array_equal(vm,interp)
            return results[0]

    expected_gain=np.sin(np.linspace(0,np.pi/2,257))**2
    winners=[]
    misses=0
    max_cost=max_gain=0.
    for name,a,b,feasible in cases():
        truth=reference(a,b)
        assert bool(truth[2])==feasible,(name,truth)
        decision,gain=execute([a.tolist(),b.tolist()])
        np.testing.assert_array_equal(decision[:3],truth[:3],err_msg=name)
        max_cost=max(max_cost,float(abs(decision[3]-truth[3])))
        max_gain=max(max_gain,float(np.max(abs(gain-expected_gain))))
        assert max_cost<1e-12 and max_gain<1e-12,name
        assert gain[0]==0 and gain[-1]==1 and np.all(np.diff(gain)>0)
        np.testing.assert_allclose(gain+gain[::-1],1,atol=1e-14,rtol=0)
        if feasible:
            winners.append([int(x) for x in decision[:3]])
        else:
            misses+=1
    rejected=0
    for data in malformed():
        execute(data,invalid=True)
        rejected+=1
    print(json.dumps(dict(engines=len(ENGINES),cuts=winners,no_match=misses,
                          malformed_per_engine=rejected,gain_points=257,
                          max_cost_error=max_cost,max_gain_error=max_gain)))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        test(args.nex.resolve(),Path(tmp))
