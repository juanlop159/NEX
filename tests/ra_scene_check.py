"""Verify perspective geometry independently and compare restoration policies over held scenes."""
import argparse,math,pathlib,tempfile
from film_test_io import run

def add(a,b):return tuple(x+y for x,y in zip(a,b))
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def scale(a,s):return tuple(x*s for x in a)
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def unit(a):return scale(a,1/math.sqrt(dot(a,a)))
def yaw(a,t):return (math.cos(t)*a[0]+math.sin(t)*a[2],a[1],-math.sin(t)*a[0]+math.cos(t)*a[2])
def reference(variant):
    out=[]
    for f in range(5):
        t=f/2-1;eye=(.25*t,.1*t,0);light=unit((.8*t+.25,.7,-1))
        for y in range(8):
            for x in range(8):
                u=(2*x+1)/8-1;v=(2*y+1)/8-1;ray=unit((u*.56,v*.56,1));hits=[]
                for id,k in ((1,1),(2,-1)):
                    center=(k*.72*t+.08*variant,k*(.12+.13*t*t),3.6+k*.42*t);radius=.85-.08*k
                    delta=sub(center,eye);closest=dot(delta,ray);perp=sub(delta,scale(ray,closest));disc=radius**2-dot(perp,perp)
                    if disc>=0:
                        d=closest-math.sqrt(disc)
                        if d>1e-5:hits.append((d,id,center,k*(1.15*t+.17*variant)))
                if hits:
                    d,id,center,angle=min(hits);normal=unit(sub(add(eye,scale(ray,d)),center));chart=yaw(normal,-angle)
                    gain=.22+.68*max(0,dot(normal,light));spec=.10*max(0,dot(normal,unit(sub(light,ray))))**8
                    stripe=.5+.5*math.sin(5*chart[0]+3*chart[1]);a,b,c=chart
                    col=(.52+.26*stripe,.19+.1*b,.10+.04*c) if id==1 else (.09+.04*b,.35+.22*stripe,.62+.12*c)
                else:id=0;chart=(u,v,0);gain=1;spec=0;col=(.12+.04*u,.18+.03*v,.26)
                target=[gain*c+spec for c in col];out.append((id,gain,spec,int(len(hits)==2),chart,target))
    return out

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    total=0;err=0.;means=[0.]*4
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for variant in (-1,0,1):
            expected=reference(variant);loss=[]
            for mode in range(4):
                outputs=[]
                for b in ('run','interpret'):
                    p=run(exe,b,'creator_ra_probe.nex',d,mode,variant);assert p.returncode==0,p.stderr;outputs.append(p.stdout)
                assert outputs[0]==outputs[1];v=list(map(float,outputs[0].splitlines()));assert len(v)==320*22;rows=[v[i:i+22] for i in range(0,len(v),22)]
                for i,(r,(id,g,s,overlap,chart,target)) in enumerate(zip(rows,expected)):
                    want=(id,g,s,overlap,*chart,*target);got=(*r[:4],r[10],r[14],r[18],r[11],r[15],r[19]);err=max(err,max(abs(a-b) for a,b in zip(want,got)));assert err<1e-12;total+=2*len(want)
                    if r[6]:
                        k=int(r[6])-1;assert k//64<i//64 and rows[k][4] and rows[k][0]==r[0]
                    assert 0<=r[7]<=1
                selected=[r for r in rows if r[5]];mse=math.fsum((r[c]-r[c+2])**2 for r in selected for c in (11,15,19))/(3*len(selected));loss.append(mse);means[mode]+=mse/3
            assert loss[2]<loss[3]<loss[1]<loss[0],loss
            print(f'variant {variant}: selected {len(selected)}, MSE {loss}',flush=True)
    print(f'PASS perspective: {total} independent geometry/appearance values, max error {err:.17g}, 12 exact route pairs, mean MSE {means}')
if __name__=='__main__':main()
