"""Independent compact seam blending and split calibration/confirmation metrics."""
import math
from material_seam_oracle import adaptive,rows,pairs,model,dist
from material_seam_cross_oracle import solve_cross
from material_heldout_eval_check import point

def query(models,id,x,y,p):
    levels=range(len(models)-1,-1,-1) if p['fallback'] else (len(models)-1,)
    for k in levels:
        val=point(models[k],id,x,y,p['min_mass_q1000']/1000,p['min_count'],p['max_variance_q1000000']/1000000)
        if val is not None:return k,val
    return -1,None

def endpoints(base,seams,p):
    result=[]
    for a,b,x,y,u,v,w in rows(seams):
        if query(base,a,x,y,p)[0]>=0 and query(base,b,u,v,p)[0]>=0:
            result.extend(((a,x,y),(b,u,v)))
    return result

def taper(d,r):
    t=max(0,1-d/r)
    return t*t*(3-2*t)

def weight(ep,id,x,y,p):
    width=p['width_q1000']/1000;radius=p['radius_q1000']/1000;gain=p['gain_q1000']/1000
    result=0
    for k,u,v in ep:
        if k!=id:continue
        if abs(u)==1:result=max(result,taper(abs(x-u),width)*taper(abs(y-v),radius))
        if abs(v)==1:result=max(result,taper(abs(y-v),width)*taper(abs(x-u),radius))
    return gain*result

def local(base,fitted,ep,id,x,y,p):
    k,a=query(base,id,x,y,p);l,b=query(fitted,id,x,y,p);assert k==l
    if a is None:return k,a,b,None,0
    w=weight(ep,id,x,y,p)
    c=[max(0,min(1,v+w*(z-v))) for v,z in zip(a,b)] if w else a[:]
    return k,a,b,c,w

def seam_metrics(base,fitted,ep,seams,p):
    out=[0.0]*11
    for a,b,x,y,u,v,w in rows(seams):
        out[0]+=1
        k,pa,pb,pc,_=local(base,fitted,ep,a,x,y,p)
        l,qa,qb,qc,_=local(base,fitted,ep,b,u,v,p)
        if k<0 or l<0:continue
        o=1 if k==l else 6
        for z,vv in enumerate((1,w*dist(pa,qa),w*dist(pb,qb),w*dist(pc,qc),w)):out[o+z]+=vv
    return out

def detail_metrics(base,fitted,ep,j,p,near):
    out=[0.0]*(18*(base[0]['charts']+1))
    for i,id in enumerate(j['ids']):
        x,y=[z/1000 for z in j['xy_q1000'][2*i:2*i+2]]
        truth=[z/1000 for z in j['rgb_q1000'][3*i:3*i+3]]
        d=min(1-abs(x),1-abs(y));off=0 if d==0 else 6 if d<=near else 12
        k,a,b,c,w=local(base,fitted,ep,id,x,y,p)
        for o in (off,18*id+off):
            out[o]+=1
            if k>=0:
                for z,v in enumerate((1,dist(a,truth),dist(b,truth),dist(c,truth),int(c!=a)),1):out[o+z]+=v
    return out

def select(base,fitted,ep,seams,detail,p,g):
    trials=[];selected=0;best=None
    for n in range(5):
        q=dict(p,gain_q1000=p['gain_q1000']*n//4)
        s=seam_metrics(base,fitted,ep,seams,q);d=detail_metrics(base,fitted,ep,detail,q,g['near_q1000']/1000)
        passed=s[1]+s[6]>=g['min_supported_pairs']
        for id in {k for k,x,y in ep}:
            for r in range(3):
                at=18*id+6*r
                budget=0 if r==0 else 3*d[at+1]*g['max_mse_increase_q1000000']/1000000
                passed=passed and d[at+1]>=g['min_points_per_group'] and d[at+4]<=d[at+2]+budget
        loss=s[4]+s[9]
        if best is None:best=loss
        if passed and loss<best:selected=n;best=loss
        trials.append([n,q['gain_q1000']/1000,int(passed),loss,s[2]+s[7]])
    return selected,trials

def detail_fixture(ys,near_x=875):
    j=dict(schema='nex-material-heldout/1',ids=[],xy_q1000=[],rgb_q1000=[])
    for id in (1,2,3):
        sign=-1 if id==2 else 1
        for y in ys:
            for x in (1000*sign,near_x*sign,500*sign,0):
                u,v=x/1000,y/1000
                if id==1:c=(.375+.0625*u+.0625*v,.375+.125*v,.5)
                elif id==2:c=(.625+.0625*u-.0625*v,.625-.125*v,.5)
                else:c=(.125,.75,.875)
                if abs(x)==1000 and id in (1,2):c=(.5+sign*.0625*v,.5+sign*.125*v,.5)
                j['ids'].append(id);j['xy_q1000'].extend((x,y));j['rgb_q1000'].extend(round(z*1000) for z in c)
    return j

def fixture():
    base=[model(s) for s in (3,5,9)];train=pairs((-750,-250,250,750))
    fitted,_,_,_=solve_cross(base,train,8,.5,4)
    calibration=pairs((-625,-125,375,875));confirmation=pairs((-875,-375,125,625))
    detail_cal=detail_fixture((-625,-125,375,875));detail_test=detail_fixture((-875,-375,125,625))
    p=dict(min_mass_q1000=100,min_count=1,max_variance_q1000000=1000000,fallback=1,width_q1000=125,radius_q1000=1000,gain_q1000=1000)
    g=dict(near_q1000=250,max_mse_increase_q1000000=0,min_points_per_group=1,min_supported_pairs=2)
    return base,fitted,train,calibration,confirmation,detail_cal,detail_test,p,g

def raster(base,fitted,ep,id,w,h,p):
    result=[[],[],[],[]]
    for iy in range(h):
        for ix in range(w):
            k,a,b,c,wt=local(base,fitted,ep,id,2*(ix+.5)/w-1,2*(iy+.5)/h-1,p)
            result[0].extend(math.floor(255*v+.5) for v in (c or (0,0,0)))
            result[1].extend([255*int(k>=0)]*3)
            result[2].extend([k+1]*3);result[3].extend([math.floor(255*wt+.5)]*3)
    return tuple(map(bytes,result))
