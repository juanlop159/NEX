"""Independent joint adaptive seam oracle; no dependency on the NEX solver."""
import math
from material_patches_oracle import hats
from material_seam_oracle import adaptive,rows

def solve_cross(base,job,steps,rate,strength,mass=.1,count=1,var=1):
    offsets=[];weights=[];original=[]
    for m in base:
        offsets.append(len(weights));weights.extend(m['mass']);original.extend(m['rgb'])
    active=[];same=mixed=0
    for a,b,x,y,u,v,w in rows(job):
        ka,pa=adaptive(base,a,x,y,mass,count,var);kb,pb=adaptive(base,b,u,v,mass,count,var)
        if pa is None or pb is None:continue
        same+=ka==kb;mixed+=ka!=kb
        h=[0.0]*len(weights)
        na=base[ka]['side']**2;nb=base[kb]['side']**2
        ia=offsets[ka]+(a-1)*na;ib=offsets[kb]+(b-1)*nb
        for k,c in enumerate(hats(base[ka]['side'],x,y)):h[ia+k]+=c
        for k,c in enumerate(hats(base[kb]['side'],u,v)):h[ib+k]-=c
        active.append((h,w))
    cols=original[:];history=[]
    denom=[a+2*strength*math.fsum(w*abs(h[i]) for h,w in active) for i,a in enumerate(weights)]
    for t in range(steps+1):
        g=[weights[i//3]*(v-original[i]) for i,v in enumerate(cols)]
        anchor=math.fsum(weights[i//3]*(v-original[i])**2 for i,v in enumerate(cols))
        terms=[]
        for h,w in active:
            for c in range(3):
                e=math.fsum(v*cols[3*k+c] for k,v in enumerate(h));terms.append(w*e*e)
                for k,v in enumerate(h):g[3*k+c]+=strength*w*v*e
        seam=math.fsum(terms);history.extend((anchor+strength*seam,anchor,seam))
        if t<steps:cols=[max(0,min(1,v-rate*g[i]/denom[i//3])) if denom[i//3]>0 else v for i,v in enumerate(cols)]
    fitted=[dict(m,rgb=cols[3*o:3*o+len(m['rgb'])]) for m,o in zip(base,offsets)]
    return fitted,history,same,mixed
