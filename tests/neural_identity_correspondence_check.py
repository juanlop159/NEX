"""Independent sparse linear stencil oracle for annotated reappearance."""
import argparse,json,pathlib,tempfile
from film_test_io import run

def stencils(tracks,f,w,h):
    stride=w*h*3
    rows=[tracks[i:i+f] for i in range(0,len(tracks),f)]
    for t in range(f):
        visible=[t*stride+3*r[t] for r in rows if r[t]>=0]
        for a in visible:
            for c in range(3):yield 0,((a+c,1),)
        for i,a in enumerate(visible):
            for b in visible[:i]:
                for c in range(3):yield 2,((a+c,1),(b+c,-1))
    for r in rows:
        visible=[(t,t*stride+3*p) for t,p in enumerate(r) if p>=0]
        for (t,a),(s,b) in zip(visible,visible[1:]):
            if s-t>1:
                for c in range(3):yield 1,((b+c,1),(a+c,-1))

def oracle(pred,target,tracks,f,w,h,weights):
    groups=[[],[],[]]
    for k,s in stencils(tracks,f,w,h):groups[k].append(s)
    metrics=[0.]*3;grad=[0.]*len(pred);distinct=0.
    for k,group in enumerate(groups):
        for s in group:
            d=sum(v*(pred[i]-target[i]) for i,v in s)
            metrics[k]+=d*d/len(group)
            if k==2:distinct+=sum(v*target[i] for i,v in s)**2/len(group)
            for i,v in s:grad[i]+=2*weights[k]*d*v/len(group)
    return metrics,grad,[len(g)//3 for g in groups],distinct

def fixture():
    f,w,h=4,4,2
    # Two differently colored points cross behind a foreground occluder.
    tracks=[0,-1,-1,3,7,-1,4,0]
    target=[.125]*(f*w*h*3)
    for t in (1,2):
        for p in (1,2):target[(t*w*h+p)*3:(t*w*h+p)*3+3]=[.4,.4,.4]
    colors=([.875,-.5,.25],[-.625,.75,.5])
    for k in range(2):
        for t in range(f):
            p=tracks[k*f+t]
            if p>=0:
                i=(t*w*h+p)*3;target[i:i+3]=colors[k]
    swapped=target.copy()
    for k in range(2):
        p=tracks[k*f+3];i=(3*w*h+p)*3;swapped[i:i+3]=colors[1-k]
    ghost=target.copy();ghost[(w*h+1)*3:(w*h+1)*3+3]=colors[0]
    return f,w,h,tracks,target,swapped,ghost

def crowded_fixture():
    # All 32 tracks have an occlusion gap, but different visible subsets.
    f,w,h=7,8,8
    tracks=[(k+3*t)%64 if (t==0 or t==6 or (t+k)%3==0) else -1
            for k in range(32) for t in range(f)]
    target=[((i*19)%101-50)/64 for i in range(f*w*h*3)]
    pred=[x+((i*11)%29-14)/128 for i,x in enumerate(target)]
    return f,w,h,tracks,target,pred

def collision_fixture():
    # Every visible pixel hashes to the same slot. Includes wraparound
    # from slot 63, maximal occupancy, and distinct epochs per frame.
    f,w,h=4,64,32
    tracks=[k*64+63 if t!=1 else -1 for k in range(32) for t in range(f)]
    target=[((i*13)%67-33)/64 for i in range(f*w*h*3)]
    pred=[x+((i*5)%17-8)/128 for i,x in enumerate(target)]
    return f,w,h,tracks,target,pred

def prefix_capacity_fixture():
    # Maximum frame/track capacity; 63 populated frame panels, with
    # different visible prefixes and an entirely hidden frame.
    f,w,h=64,8,8
    tracks=[(k+3*t)%64 if t==0 or t==63 or (t>1 and (t+k)%5!=0) else -1
            for k in range(32) for t in range(f)]
    target=[((i*19)%101-50)/64 for i in range(f*w*h*3)]
    pred=[x+((i*11)%29-14)/128 for i,x in enumerate(target)]
    return f,w,h,tracks,target,pred

def near(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):assert abs(x-y)<=1e-10*(1+abs(y)),(x,y)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path)
    p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True);f,w,h,tracks,target,swap,ghost=fixture()
    weights=(.5,.75,1.25)
    clean=oracle(target,target,tracks,f,w,h,weights)
    wrong=oracle(swap,target,tracks,f,w,h,weights)
    invisible=oracle(ghost,target,tracks,f,w,h,weights)
    assert clean[0]==[0]*3 and min(wrong[0])>0 and clean[0]==invisible[0]
    assert clean[3]>0 and clean[2]==[5,2,2]
    perturbed=[x+((i*7)%13-6)/32 for i,x in enumerate(target)]
    m,g,_,_=oracle(perturbed,target,tracks,f,w,h,weights)
    def loss(x):return sum(a*b for a,b in zip(weights,oracle(x,target,tracks,f,w,h,weights)[0]))
    for i in range(len(target)):
        x=perturbed.copy();y=x.copy();x[i]+=1e-5;y[i]-=1e-5
        assert abs((loss(x)-loss(y))/2e-5-g[i])<1e-8
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);file=d/'identity-fixture.json'
        outputs=[]
        for route in ((a.route,) if a.route else ('run','interpret')):
            actual=[]
            for pred,ref,pts in ((target,target,tracks),(swap,target,tracks),(ghost,target,tracks),
                                 (perturbed,target,tracks),(target,[0.]*len(target),tracks)):
                file.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=pred,target=ref,tracks=pts)))
                raw=file.read_bytes()
                q=run(exe,route,'creator_identity_correspondence_check.nex',d,f,w,h,500,750,1250)
                assert q.returncode==0,q.stderr
                got=json.loads(q.stdout);want=oracle(pred,ref,pts,f,w,h,weights)
                assert got['schema']=='nex-identity-correspondence/1'
                near(got['metrics'],want[0]);near(got['grad'],want[1]);assert got['counts']==want[2]
                assert abs(got['distinct']-want[3])<1e-10 and file.read_bytes()==raw
                actual.append(q.stdout)
            for bad in ([0,1,2,3,7,-1,4,0],[0,-1,-1,3,0,-1,4,0],
                        [0,-2,-1,3,7,-1,4,0],[0,-1,-1,8,7,-1,4,0]):
                file.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=target,target=target,tracks=bad)))
                q=run(exe,route,'creator_identity_correspondence_check.nex',d,f,w,h,500,750,1250)
                assert q.returncode!=0
            cf,cw,ch,ct,cy,cp=crowded_fixture()
            for weights_i in ((500,750,1250),(0,0,1000),(1000,0,0),(0,1000,0)):
                file.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=cp,target=cy,tracks=ct)))
                raw=file.read_bytes()
                q=run(exe,route,'creator_identity_correspondence_check.nex',d,cf,cw,ch,*weights_i)
                assert q.returncode==0,q.stderr
                got=json.loads(q.stdout)
                want=oracle(cp,cy,ct,cf,cw,ch,tuple(x/1000 for x in weights_i))
                near(got['metrics'],want[0]);near(got['grad'],want[1]);assert got['counts']==want[2]
                assert abs(got['distinct']-want[3])<1e-10 and file.read_bytes()==raw
                actual.append(q.stdout)
            cf,cw,ch,ct,cy,cp=collision_fixture()
            file.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=cp,target=cy,tracks=ct)))
            raw=file.read_bytes()
            q=run(exe,route,'creator_identity_correspondence_check.nex',d,cf,cw,ch,500,750,1250)
            assert q.returncode==0,q.stderr
            got=json.loads(q.stdout);want=oracle(cp,cy,ct,cf,cw,ch,weights)
            near(got['metrics'],want[0]);near(got['grad'],want[1]);assert got['counts']==want[2]==[96,32,1488]
            assert abs(got['distinct']-want[3])<1e-10 and file.read_bytes()==raw
            actual.append(q.stdout)
            duplicate=ct.copy();duplicate[31*cf+3]=duplicate[3]
            file.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=cp,target=cy,tracks=duplicate)))
            q=run(exe,route,'creator_identity_correspondence_check.nex',d,cf,cw,ch,500,750,1250)
            assert q.returncode!=0
            cf,cw,ch,ct,cy,cp=prefix_capacity_fixture()
            file.write_text(json.dumps(dict(schema='nex-identity-fixture/1',pred=cp,target=cy,tracks=ct)))
            raw=file.read_bytes()
            q=run(exe,route,'creator_identity_correspondence_check.nex',d,cf,cw,ch,500,750,1250)
            assert q.returncode==0,q.stderr
            got=json.loads(q.stdout);want=oracle(cp,cy,ct,cf,cw,ch,weights)
            near(got['metrics'],want[0]);near(got['grad'],want[1]);assert got['counts']==want[2]
            assert abs(got['distinct']-want[3])<1e-10 and file.read_bytes()==raw
            actual.append(q.stdout)
            outputs.append(actual)
        if len(outputs)==2:assert outputs[0]==outputs[1]
    print('PASS identity correspondence: occlusion gap, swap sensitivity, masked gradient, invalid tracks')
if __name__=='__main__':main()
