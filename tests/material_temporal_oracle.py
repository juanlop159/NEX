"""Independent temporal regression, held-history test and reconstruction oracle."""
import math
from material_online_fixture import albedo,dist
from material_online_oracle import solve
from mesh_transfer_check import display,evalc

def track(j,rgb,sources,i,p):
    area=j['width']*j['height'];f=i//area;best={}
    for at in (k-1 for k in sources):
        old=at//area
        if not max(0,f-p['lookback'])<=old<f:continue
        if (j['ids'][at],j['faces'][at])!=(j['ids'][i],j['faces'][i]):continue
        d=dist(j,i,at)
        if d>=(p['radius_q1000']/1000)**2:continue
        a=albedo(j,rgb,at)
        if a is not None and (old not in best or (d,at)<best[old][:2]):best[old]=(d,at,a)
    return [(k,at+1,a) for k,(d,at,a) in sorted(best.items())]

def regression(rows,t):
    mean=sum(x[0] for x in rows)/len(rows)
    den=sum((x[0]-mean)**2 for x in rows)
    slopes=[];pred=[]
    for c in range(3):
        y=sum(x[2][c] for x in rows)/len(rows)
        slope=sum((x[0]-mean)*(x[2][c]-y) for x in rows)/den
        slopes.append(slope);pred.append(y+slope*(t-mean))
    return pred,slopes

def forecast(rows,f,p):
    n=len(rows);out=[0,0,n,0,0];pred=None
    if n<p['min_frames']:out[0]=2;return out,pred
    latest,prior=rows[-1],rows[-2]
    if f-latest[0]>p['max_gap']:out[0]=3;return out,pred
    def bounded(q,s):return all(0<=x<=1000 for x in q) and all(abs(x)<=p['max_slope_q1000'] for x in s)
    q,s=regression(rows[:-1],latest[0])
    if not bounded(q,s):out[0]=4;return out,pred
    errors=[a-b for a,b in zip(q,latest[2])]
    base=sum((a-b)**2 for a,b in zip(prior[2],latest[2]));fit=sum(e*e for e in errors)
    out[3:5]=[math.floor(base+.5),math.floor(fit+.5)]
    if max(map(abs,errors))>p['max_validation_error_q1000'] or base-fit<=p['min_gain_sse_q1000000']:out[0]=5;return out,pred
    q,s=regression(rows,f)
    if not bounded(q,s) or max(abs(a-b) for a,b in zip(q,latest[2]))>p['max_forecast_delta_q1000']:out[0]=4;return out,pred
    out[0]=7;out[1]=latest[1]
    return out,q

def temporal(j,rgb,obs,eligible,seed,p,u,v):
    online,_,_,report=solve(j,rgb,obs,eligible,seed,p,u)
    area=j['width']*j['height'];t=j['frames'];n=area*t
    result=[online[0][:]]+[[0]*n for _ in range(5)]
    for i,reason in enumerate(online[1]):
        if reason!=6 and not(reason==4 and v['allow_gap']):continue
        if not v['gain_q1000']:result[1][i]=1;continue
        f=i//area;rows=track(j,rgb,report['frame_sources'][f],i,v)
        out,pred=forecast(rows,f,v)
        if out[0]==7:
            old=online[0][3*i:3*i+3]
            vals=[evalc(j['curves'][9*i+3*c:9*i+3*c+3],pred[c]/1000) for c in range(3)]
            if min(vals)<0 or (v['gain_q1000']<1000 and 255 in old):
                out[0]=6;out[1]=0
            else:
                if v['gain_q1000']<1000:
                    for c,q in enumerate(vals):
                        x=(old[c]/255)**2;b=x/((1-x)*j['exposure'])
                        vals[c]=b+v['gain_q1000']*(q-b)/1000
                result[0][3*i:3*i+3]=[display(x,j['exposure']) for x in vals]
                if reason==4:out[0]=8
        for k,x in enumerate(out,1):result[k][i]=x
    counts=[result[1][f*area:(f+1)*area].count(k) for f in range(t) for k in range(9)]
    meta=dict(schema='nex-material-temporal-trend/1',before_frame=seed['before_frame'],end_frame=p['end_frame'],counts=counts,online=report)
    return result,online,meta
