"""Independent quantized confirmation and moving-object counterfactuals."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_paired_positive_calibration_check import fixture
from neural_paired_trajectory_oracle import bank,decode,byte,objective,guard
from neural_paired_alignment_calibration_check import swapped,alignment
from neural_paired_trajectory_check import near
from neural_motion_stencil_check import oracle

def delta(a,b):return [u-v for u,v in zip(a,b)]
def activity(a,l):
    stride=l['width']*l['height']*3
    return sum((a[i]-a[i-stride])**2 for i in range(stride,len(a)))/(len(a)-stride)
def support(rows):
    values=[]
    for l,_,x,y,_,_ in rows:
        a,b=map(lambda v:list(map(byte,v)),(x,y))
        values.append([activity(a,l),activity(b,l),activity(delta(a,b),l)])
    return [min(row[i] for row in values) for i in range(3)]
def energy(m,pair,ac,mi):
    return ac*(m[0]+pair*m[3])+mi*(m[1]+m[2]+pair*(m[4]+m[5]))
def score(ck,rows,steps,method,spatial,temporal,pair,ac,mi,gain):
    hist=[];motion=[];detail=[]
    for l,start,x,y,a,b in rows:
        p,q,x,y=[list(map(byte,v)) for v in (decode(ck,a,l,start,steps,method,gain),decode(ck,b,l,start,steps,method,gain),x,y)]
        hist.append(objective(p,q,x,y,l,spatial,temporal,pair))
        dims=(l['frames'],l['width'],l['height'],ac,mi)
        ma=oracle(p,x,*dims)[0];mb=oracle(q,y,*dims)[0];md=oracle(delta(p,q),delta(x,y),*dims)[0]
        motion.append([(u+v)/2 for u,v in zip(ma,mb)]+md);detail.append([ma,mb,md])
    m=[sum(r[0][i] for r in hist)/len(hist) for i in range(13)]
    v=[sum(r[i] for r in motion)/len(motion) for i in range(6)]
    return m,hist,v,detail,m[0]+energy(v,pair,ac,mi)
def fullguard(a,b):
    return int(guard(a[1],b[1]) and all(
        v<=u for ra,rb in zip(a[3],b[3]) for ca,cb in zip(ra,rb)
        for u,v in zip(ca,cb)))
def expected(base,fit,rows,choice,*args):
    pair,ac,mi=args[-3:]
    n=score(base,rows,*args,0);p=score(base,rows,*args,1)
    q=score(fit,rows,*args,choice/1000);s=score(fit,swapped(rows),*args,choice/1000)
    a=alignment(q,s);sup=support(rows)
    flags=[int(min(sup)>0),fullguard(n,q),fullguard(p,q),fullguard(s,q),a[0],
           int(q[0][0]<min(n[0][0],p[0][0])),
           int(energy(q[2],pair,ac,mi)<min(energy(v[2],pair,ac,mi) for v in (n,p,s)))]
    return dict(neutral=n[0],prior=p[0],chosen=q[0],swapped=s[0],
                motion=[v[2] for v in (n,p,q,s)],joint=[v[4] for v in (n,p,q,s)],
                support=sup,flags=flags,alignment=a,eligible=int(all(flags)))
def moving(meta):
    # Same background and object colors, opposite motion, explicit occluding bar.
    # Synthetic fixture only, not training data or perceptual quality evidence.
    f,w,h=4,4,4;rgb=[]
    for direction in (1,-1):
        for t in range(f):
            center=t if direction==1 else w-1-t
            for y in range(h):
                for x in range(w):
                    color=(20,35,50)
                    if x==center and y in (1,2):color=(240,100,40)
                    if x==2 and y==1:color=(80,120,140)
                    rgb.extend(color)
    return dict(schema='nex-token-clips/1',encoder=meta,clips=2,frames=f,width=w,height=h,
                contexts=[[1.,0.,0.,0.]*3,[-1.,0.,0.,0.]*3],rgb8=rgb)
def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path)
    p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True);base,fit,_,_=fixture()
    reverse=dict(fit,weights=fit['weights'][:]);reverse['weights'][-4]*=-1
    static=moving(base['encoder']);static.update(width=2,height=2,frames=3,rgb8=[255]*36+[0]*36)
    dynamic=moving(base['encoder']);args=(1,0,.75,1,.5,.7,1.25)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'factorized-flow.json';f=d/'motion-factorized-flow.json';c=d/'token-confirmation.json'
        b.write_text(json.dumps(base));original=b.read_bytes();results=[]
        for route in ((a.route,) if a.route else ('run','interpret')):
            route_out=[]
            for candidate,data in ((fit,static),(fit,dynamic),(reverse,dynamic),(base,dynamic)):
                f.write_text(json.dumps(candidate));c.write_text(json.dumps(data))
                frozen=f.read_bytes(),c.read_bytes()
                want=expected(base,candidate,bank(base,data,311,2),250,*args)
                q=run(exe,route,'creator_motion_confirm.nex',d,311,1,0,750,1000,500,700,1250,250)
                assert q.returncode==0,q.stderr
                actual=json.loads(q.stdout);assert actual['schema']=='nex-motion-confirmation/1'
                assert actual['choice_q1000']==250
                for k in ('neutral','prior','chosen','swapped','motion','joint','support','alignment'):
                    near(actual[k],want[k])
                assert actual['flags']==want['flags'] and actual['eligible']==want['eligible']
                assert actual['flags'][0]==int(data is dynamic)
                if data is static:assert actual['alignment'][0]==1 and actual['eligible']==0
                if candidate is base:assert actual['eligible']==0 and actual['alignment'][0]==0
                assert b.read_bytes()==original and (f.read_bytes(),c.read_bytes())==frozen
                route_out.append(actual)
            results.append(route_out)
        if len(results)==2:assert results[0]==results[1]
    print('PASS motion confirmation: static refusal, dynamic independent oracle, fixed gain and route parity')
if __name__=='__main__':main()
