"""Independent analytic transfer inversion and causal history oracle."""
import argparse, math, pathlib, subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]
def display(v,e):
    x=max(0,v)*e
    return math.floor(255*math.sqrt(x/(1+x))+.5)
def inverse(k,b,e):
    a,d,q=k
    if b==255 or min(d,d+2*q)<.02 or a< -1e-9 or b<display(a,e) or b>display(a+d+q,e):return 0.,0
    x=(b/255)**2;v=min(a+d+q,max(a,x/((1-x)*e)))-a
    if abs(q)<1e-12:return v/d,1
    # Stable root of the quadratic, avoiding subtractive cancellation.
    return 2*v/(d+math.sqrt(max(0,d*d+4*q*v))),1
def curve(kind,c):
    a=.02*(c+1);d=.4+.12*c;q=-.08*c
    if kind==1:q=.17
    if kind==2:d=.01;q=0
    if kind==3:d=.4;q=-.4
    if kind==4:a=10000
    if kind==5:a=.6
    return a,d,q
def evalc(k,a):return k[0]+a*(k[1]+a*k[2])
def memory(variant,blend):
    rows=[]
    for i in range(24):
        f=i//6;x=i%3;y=(i//3)%2;cs=[];obs=[];target=[];base=[]
        for c in range(3):
            a=.2+.1*x+.08*y+.12*c;k=[.02*(1+f),.4+.25*f+.1*c,-.07*c]
            if variant==1 and f<2 and x==0:k[1:]=[.01,0]
            if variant==2 and f<2 and y==1:k[0]=10000
            cs.append(k);target.append(display(evalc(k,a),1));base.append(target[-1] if f<2 else 90+10*c);obs.append(inverse(k,base[-1],1))
        rows.append((f,x,y,cs,base,target,obs))
    out=[];n0=n1=0;restored=0
    for i,(f,x,y,cs,base,target,obs) in enumerate(rows):
        src=0;support=0;rgb=base.copy()
        if f>=2 and blend:
            candidates=[(j,r) for j,r in enumerate(rows[:6*f]) if r[0]<2 and r[1:3]==(x,y) and all(ok for _,ok in r[-1])]
            if candidates:
                src=candidates[-1][0]+1;support=len(candidates);restored+=1
                weights=[1/(f-r[0]) for j,r in candidates]
                for c in range(3):
                    a=sum(w*r[-1][c][0] for w,(j,r) in zip(weights,candidates))/sum(weights);v=evalc(cs[c],a)
                    if blend<1000:
                        q=(base[c]/255)**2;v=q/(1-q)+(v-q/(1-q))*blend/1000
                    rgb[c]=display(v,1)
        if f>=2:
            n0+=sum((a-b)**2 for a,b in zip(base,target));n1+=sum((a-b)**2 for a,b in zip(rgb,target))
        out.extend([src,support]);out.extend(v for triple in zip(base,target,rgb) for v in triple)
    return out,restored,n0,n1

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    def call(route,tool,*a):
        p=subprocess.run([str(exe),route,str(ROOT/'tools'/tool),*map(str,a)],capture_output=True,text=True,timeout=180);assert p.returncode==0,p.stderr;return p.stdout
    err=0;count=0;rejections=0
    for kind in range(6):
        for e in (.1,1,8):
            expected=[v for c in range(3) for v in curve(kind,c)]
            for c in range(3):
                k=curve(kind,c)
                for i in range(11):
                    b=display(evalc(k,i/10),e);v,ok=inverse(k,b,e);expected.extend((b,v,ok));rejections+=not ok
            a=call('run','creator_mesh_transfer_probe.nex',kind,e);b=call('interpret','creator_mesh_transfer_probe.nex',kind,e);assert a==b
            got=list(map(float,a.splitlines()));assert len(got)==len(expected)
            diff=max(abs(x-y) for x,y in zip(got,expected));err=max(err,diff);assert diff<3e-8,(kind,e,diff);count+=2*len(got)
    print(f'PASS curve: {count} numerical values across routes, max error {err:.17g}, {rejections} ambiguous/saturated channel refusals per route')
    total=0
    for variant in range(3):
        for blend in (0,500,1000):
            expected,n,base,restored=memory(variant,blend)
            a=call('run','creator_mesh_transfer_memory_probe.nex',blend,variant);b=call('interpret','creator_mesh_transfer_memory_probe.nex',blend,variant);assert a==b
            got=list(map(int,a.splitlines()));assert got==expected,(variant,blend,[(i,x,y) for i,(x,y) in enumerate(zip(got,expected)) if x!=y][:10]);total+=2*len(got)
            if blend:assert restored<base
            print(f'memory variant={variant} blend={blend}: recovered={n}, RGB8 SSE {base}->{restored}')
    print(f'PASS memory: {total} exact independent output values, 9 route pairs')
if __name__=='__main__':main()
