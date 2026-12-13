"""Independent earlier-frame RGB reconstruction reference; no model or image target input."""
import math

def solve(a,b):
    rows=[list(r)+[v] for r,v in zip(a,b)]
    for i in range(3):
        j=max(range(i,3),key=lambda j:abs(rows[j][i]));rows[i],rows[j]=rows[j],rows[i]
        z=rows[i][i];rows[i]=[v/z for v in rows[i]]
        for j in range(3):
            if j!=i:
                z=rows[j][i];rows[j]=[a-z*b for a,b in zip(rows[j],rows[i])]
    return [r[-1] for r in rows]

def restore(job,rgb,observed,eligible):
    n=len(observed);area=job['height']*job['width'];mode=job['method'];horizon=job['horizon'];blend=job['blend_q1000']/1000
    ids=job['ids'];uv=list(zip(*[iter(v/1000 for v in job['uv_q1000'])]*2));radius=job['radius_q1000']/1000
    rgb=[v/255 for v in rgb];out=rgb.copy();sources=[0]*n;methods=[0]*n;ages=[0]*n
    for i in range(n):
        if not (mode and blend and eligible[i] and not observed[i]):continue
        f=i//area;start=max(0,f-(1 if mode==1 else horizon))*area
        samples=[j for j in range(start,f*area) if observed[j] and ids[j]==ids[i]]
        def dist(j):return sum((a-b)**2 for a,b in zip(uv[i],uv[j]))
        near=[j for j in samples if dist(j)<=radius*radius]
        if not near:continue
        j=min(near,key=lambda j:(dist(j),-j));sources[i]=j+1;ages[i]=f-j//area;methods[i]=1;color=rgb[3*j:3*j+3]
        if mode==3 and len(samples)>=6 and all(min(uv[j][k] for j in samples)<=uv[i][k]<=max(uv[j][k] for j in samples) for k in range(2)):
            x=[(1,*uv[j]) for j in samples];nobs=len(x)
            cov=[[sum((a[k]-sum(r[k] for r in x)/nobs)*(a[l]-sum(r[l] for r in x)/nobs) for a in x) for l in (1,2)] for k in (1,2)]
            if cov[0][0]*cov[1][1]-cov[0][1]**2>1e-6:
                mat=[[sum(r[k]*r[l] for r in x)+(1e-6 if k==l and k>0 else 0) for l in range(3)] for k in range(3)]
                color=[]
                for c in range(3):
                    b=[sum(r[k]*rgb[3*j+c] for r,j in zip(x,samples)) for k in range(3)]
                    coef=solve(mat,b);color.append(max(0,min(1,sum(a*b for a,b in zip(coef,(1,*uv[i]))))))
                methods[i]=2
        for c in range(3):out[3*i+c]=rgb[3*i+c]+blend*(color[c]-rgb[3*i+c])
    return bytes(math.floor(255*max(0,min(1,v))+.5) for v in out),sources,methods,ages
