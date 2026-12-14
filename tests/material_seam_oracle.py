"""Independent dense seam objective and a fixture with reversed chart coordinates."""
import math
from material_patches_oracle import hats,render
from material_heldout_eval_check import point

def model(side):
    mass=[];count=[];rgb=[];variance=[]
    for chart in (1,2,3):
        for y in range(side):
            for x in range(side):
                u=2*x/(side-1)-1;v=2*y/(side-1)-1
                valid=not (chart==2 and side==9 and x==0 and y>=4)
                mass.append(2 if valid else 0);count.append(2 if valid else 0);variance.append(0)
                if chart==1: c=(.375+.0625*u+.0625*v,.375+.125*v,.5)
                elif chart==2:c=(.625+.0625*u-.0625*v,.625-.125*v,.5)
                else:c=(.125,.75,.875)
                rgb.extend(c if valid else (0,0,0))
    return dict(schema='nex-material-patches/1',side=side,charts=3,mass=mass,count=count,rgb=rgb,variance=variance)

def pairs(ys):
    j=dict(schema='nex-material-seams/1',ids=[],xy_q1000=[],weight_q1000=[])
    for i,y in enumerate(ys):
        j['ids'].extend((1,2));j['xy_q1000'].extend((1000,y,-1000,-y));j['weight_q1000'].append(1000 if i%2==0 else 500)
    return j

def fixtures():
    base=[model(s) for s in (3,5,9)]
    train=pairs((-750,-250,250,750))
    held=pairs((-875,-375,125,625))
    detail=dict(schema='nex-material-heldout/1',ids=[],xy_q1000=[],rgb_q1000=[])
    # True boundary color is halfway between the two synthetic biased charts.
    # Interior targets preserve the original chart-specific detail.
    for chart in (1,2,3):
        for x,y in ((-1000,-375),(1000,125),(-625,375),(625,-625)):
            u=x/1000;v=y/1000
            if chart==1: c=(.375+.0625*u+.0625*v,.375+.125*v,.5)
            elif chart==2:c=(.625+.0625*u-.0625*v,.625-.125*v,.5)
            else:c=(.125,.75,.875)
            if chart==1 and x==1000:c=(.5+.0625*v,.5+.125*v,.5)
            if chart==2 and x==-1000:c=(.5-.0625*v,.5-.125*v,.5)
            detail['ids'].append(chart);detail['xy_q1000'].extend((x,y));detail['rgb_q1000'].extend(round(z*1000) for z in c)
    assert set(tuple(train['xy_q1000'][i:i+4]) for i in range(0,len(train['xy_q1000']),4)).isdisjoint(tuple(held['xy_q1000'][i:i+4]) for i in range(0,len(held['xy_q1000']),4))
    return base,train,held,detail

def rows(job):
    for i,w in enumerate(job['weight_q1000']):
        a,b=job['ids'][2*i:2*i+2];x,y,u,v=(z/1000 for z in job['xy_q1000'][4*i:4*i+4])
        yield a,b,x,y,u,v,w/1000

def dense(m,job,mass,count,var):
    n=m['side']**2
    result=[]
    for a,b,x,y,u,v,w in rows(job):
        if point(m,a,x,y,mass,count,var) is None or point(m,b,u,v,mass,count,var) is None:continue
        va=hats(m['side'],x,y);vb=hats(m['side'],u,v)
        coeff=[0.0]*(m['charts']*n)
        coeff[(a-1)*n:a*n]=va;coeff[(b-1)*n:b*n]=[-z for z in vb]
        result.append((coeff,w))
    return result

def solve(m,job,steps,rate,strength,mass=.1,count=1,var=1):
    active=dense(m,job,mass,count,var)
    cols=m['rgb'][:];original=cols[:];weights=m['mass']
    d=[a+2*strength*math.fsum(w*abs(h[i]) for h,w in active) for i,a in enumerate(weights)]
    history=[]
    for t in range(steps+1):
        g=[weights[i//3]*(v-original[i]) for i,v in enumerate(cols)]
        anchor=math.fsum(weights[i//3]*(v-original[i])**2 for i,v in enumerate(cols))
        terms=[]
        for h,w in active:
            for c in range(3):
                e=math.fsum(a*cols[3*k+c] for k,a in enumerate(h))
                terms.append(w*e*e)
                for k,a in enumerate(h):g[3*k+c]+=strength*w*a*e
        seam=math.fsum(terms)
        history.extend((anchor+strength*seam,anchor,seam))
        if t<steps:cols=[max(0,min(1,v-rate*g[i]/d[i//3])) if d[i//3]>0 else v for i,v in enumerate(cols)]
    return dict(m,rgb=cols),history,len(active)

def adaptive(models,id,x,y,mass,count,var):
    for k in range(len(models)-1,-1,-1):
        p=point(models[k],id,x,y,mass,count,var)
        if p is not None:return k,p
    return -1,None

def dist(a,b):
    return math.fsum((x-y)**2 for x,y in zip(a,b))

def held_eval(base,fitted,held,mass=.1,count=1,var=1):
    out=[0.0]*9
    for a,b,x,y,u,v,w in rows(held):
        out[0]+=1
        ka,pa=adaptive(base,a,x,y,mass,count,var);kb,pb=adaptive(base,b,u,v,mass,count,var)
        la,qa=adaptive(fitted,a,x,y,mass,count,var);lb,qb=adaptive(fitted,b,u,v,mass,count,var)
        assert (ka,kb)==(la,lb)
        if ka<0 or kb<0:continue
        off=1 if ka==kb else 5
        out[off]+=1;out[off+1]+=w*dist(pa,pb);out[off+2]+=w*dist(qa,qb);out[off+3]+=w
    return out

def detail_eval(base,fitted,j,mass=.1,count=1,var=1):
    out=[0.0]*(14*(base[0]['charts']+1))
    for i,id in enumerate(j['ids']):
        x,y=[v/1000 for v in j['xy_q1000'][2*i:2*i+2]]
        target=[v/1000 for v in j['rgb_q1000'][3*i:3*i+3]]
        ka,a=adaptive(base,id,x,y,mass,count,var);kb,b=adaptive(fitted,id,x,y,mass,count,var)
        assert ka==kb
        region=0 if abs(x)==1 or abs(y)==1 else 7
        for o in (region,14*id+region):
            out[o]+=1
            if ka>=0:
                k=1 if ka==len(base)-1 else 4
                out[o+k]+=1;out[o+k+1]+=dist(a,target);out[o+k+2]+=dist(b,target)
    return out

def raster(models,id,w,h,mass=.1,count=1,var=1):
    rr=[render(m,id,w,h,mass,count,var) for m in models]
    rgb=[];mask=[];levels=[]
    for i in range(w*h):
        k=next((k for k in range(len(rr)-1,-1,-1) if rr[k][1][3*i]),-1)
        rgb.extend(rr[k][0][3*i:3*i+3] if k>=0 else (0,0,0))
        mask.extend([255*(k>=0)]*3);levels.extend([k+1]*3)
    return tuple(map(bytes,(rgb,mask,levels)))
