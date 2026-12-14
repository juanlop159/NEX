"""Independent historical material reconstruction, using analytic quadratic roots."""
import math
from mesh_transfer_check import display, inverse, evalc

def restore(j,base,obs,eligible,policy, *, raw_variance=False):
    area=j['width']*j['height']; n=area*j['frames']; e=j['exposure']; ids=j['ids']; faces=j['faces']; chart=j['chart']; curves=j['curves']
    radius=policy['radius_q1000']/1000; threshold=policy['threshold_q1000']/1000; cap=radius**2; limit=threshold**2
    blend=policy['blend_q1000']/1000; horizon=policy['horizon']; mode=policy['method']; bank={}
    def inv(i):
        vals=[inverse(curves[9*i+3*c:9*i+3*c+3],base[3*i+c],e) for c in range(3)]
        return [a for a,ok in vals] if all(ok for a,ok in vals) else None
    for i in range(n):
        if ids[i] and obs[i]:
            v=inv(i)
            if v is not None:bank[i]=v
    def distance(a,b):return math.fsum((x-y)**2 for x,y in zip(a,b))/3
    def aggregate(rows,anchor,m):
        k,dist,age=anchor; seed=bank[k]
        if m==2:return seed,1,0.,math.sqrt(dist)
        rad=radius if m==1 else min(radius,max(radius/4,2*math.sqrt(dist)+1e-6)); r2=rad**2
        weighted=[]
        for j,d,age in rows:
            if d>=r2:continue
            col=bank[j]; weight=(1-d/r2)/age
            if m==3:
                delta=distance(col,seed)
                if delta>=limit:continue
                weight*=1-delta/limit
            weighted.append((weight,col))
        den=math.fsum(w for w,_ in weighted);mean=[math.fsum(w*c[k] for w,c in weighted)/den for k in range(3)]
        var=math.fsum(w*distance(c,mean) for w,c in weighted)/den
        return mean,len(weighted),var,rad
    out=bytearray(base);src=[0]*n;support=[0]*n;var=[0]*n;scale=[0]*n;methods=[0]*n
    for i in range(n):
        if not (eligible[i] and ids[i] and blend and mode) or (blend<1 and 255 in base[3*i:3*i+3]):continue
        f=i//area; rows=[]
        for k in bank:
            age=f-k//area
            if not 0<age<=horizon or (ids[i],faces[i])!=(ids[k],faces[k]):continue
            d=math.fsum((a-b)**2 for a,b in zip(chart[3*i:3*i+3],chart[3*k:3*k+3]))
            if d<cap:rows.append((k,d,age))
        if not rows:continue
        anchor=min(rows,key=lambda x:(x[1],-x[0]));method=mode
        if mode==5:method=1 if aggregate(rows,anchor,1)[2]<=limit/4 else 4
        if method==4:
            candidate=inv(i)
            if candidate is None:continue
            qualified=[r for r in rows if distance(bank[r[0]],candidate)<limit]
            if not qualified:continue
            anchor=min(qualified,key=lambda r:(r[1]/cap+distance(bank[r[0]],candidate)/limit,-r[0]))
            rows=[r for r in qualified if distance(bank[r[0]],bank[anchor[0]])<limit]
        col,support[i],v,s=aggregate(rows,anchor,3 if method==4 else method)
        src[i]=anchor[0]+1;var[i]=v if raw_variance else math.floor(1e6*v+.5);scale[i]=math.floor(1000*s+.5);methods[i]=method
        for c in range(3):
            k=3*i+c; value=evalc(curves[9*i+3*c:9*i+3*c+3],col[c])
            if blend<1:
                q=(base[k]/255)**2;old=q/((1-q)*e);value=old+blend*(value-old)
            out[k]=display(value,e)
    return bytes(out),src,support,var,scale,methods
