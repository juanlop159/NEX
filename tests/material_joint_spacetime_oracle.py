"""Independent pivoted-elimination space-time oracle; no NEX numerical code."""
import math
from material_online_fixture import albedo
from material_online_oracle import solve
from material_causal_chart_oracle import project
from texture_field_oracle import fit,predict
from mesh_transfer_check import display,evalc

def basis(x,y,f,origin,d):
    b=[1,x,y,x*y]
    return b+[(f-origin)/7*v for v in b] if d==8 else b

def rows(j,rgb,seed,sources,id,f,p):
    area=j['width']*j['height'];obj,face,axis=seed['charts'][id-1];out=[]
    for s in sources:
        i=s-1;old=i//area
        assert old<f
        if old<max(0,f-p['lookback']) or (j['ids'][i],j['faces'][i])!=(obj,face):continue
        q=albedo(j,rgb,i);assert q is not None
        xyz=j['chart'][3*i:3*i+3];xy=project(xyz,axis)
        out.append((old,s,*xy,*[v/1000 for v in q],*xyz))
    return out

def local(rows,xyz,radius):
    near=[]
    for r in rows:
        d=math.fsum((v-w)**2 for v,w in zip(xyz,r[7:10]))
        if d<radius**2:near.append((r[0],d,r[1]))
    if not near:return 0,0,-1
    f,d,s=min(near,key=lambda k:(-k[0],k[1],k[2]))
    return len(set(k[0] for k in near)),s,f

def train(rows,d,origin,ridge):
    if len(rows)<d:return None
    try:return fit([basis(r[2],r[3],r[0],origin,d) for r in rows],[r[4:7] for r in rows],[1]*len(rows),ridge)
    except AssertionError:return None

def pred(w,x,y,f,origin):
    return predict(w,basis(x,y,f,origin,len(w)//3))

def bounded(w,x,y,f,origin,slope):
    a=pred(w,x,y,f,origin);b=pred(w,x,y,f-1,origin)
    return all(0<=u<=1 and abs(u-v)<=slope for u,v in zip(a,b))

def model(rows,f,p):
    out=[2,rows,None,None,0,0,0.,0.];frames=sorted({r[0] for r in rows})
    for old in frames:
        frame=[r for r in rows if r[0]==old]
        if len(frame)<p['min_points_frame'] or train(frame,4,old,0) is None:
            out[0]=3;return out
    if len(frames)<p['min_frames']:return out
    prior,latest=frames[-2:]
    if f-latest>p['max_gap']:out[0]=4;return out
    history=[r for r in rows if r[0]<latest];held=[r for r in rows if r[0]==latest]
    ridge=p['ridge_q1000000']/1e6;w=train(history,8,latest,ridge);base=train([r for r in history if r[0]==prior],4,latest,ridge)
    if w is None or base is None:out[0]=3;return out
    bs=ms=0.;valid=True
    for r in held:
        if local(history,r[7:10],p['radius_q1000']/1000)[0]<p['min_local_frames']:out[0]=5;return out
        b=pred(base,r[2],r[3],latest,latest);q=pred(w,r[2],r[3],latest,latest)
        if not bounded(w,r[2],r[3],latest,latest,p['max_slope_q1000']/1000) or any(x<0 or x>1 for x in b):out[0]=6;return out
        bs+=sum((x-y)**2 for x,y in zip(b,r[4:7]));ms+=sum((x-y)**2 for x,y in zip(q,r[4:7]))
        valid=valid and all(abs(x-y)<=p['max_validation_error_q1000']/1000 for x,y in zip(q,r[4:7]))
    out[4:8]=[latest,len(held),bs,ms]
    if not valid or bs-ms<=3*len(held)*p['min_mse_gain_q1000000']/1e6:out[0]=6;return out
    w=train(rows,8,latest,ridge);base=train(held,4,latest,ridge)
    if w is None or base is None:out[0]=3;return out
    out[0:4]=[7,rows,w,base];return out

def joint(j,rgb,obs,eligible,seed,p,u,q):
    online,_,_,report=solve(j,rgb,obs,eligible,seed,p,u)
    area=j['width']*j['height'];t=j['frames'];n=area*t;out=[online[0][:]]+[[0]*n for _ in range(6)];status=[]
    for f in range(t):
        models=[model(rows(j,rgb,seed,report['frame_sources'][f],id,f,q),f,q) for id in range(1,len(seed['charts'])+1)] if seed['before_frame']<=f<p['end_frame'] and q['gain_q1000'] else []
        status.extend([m[0] for m in models] if models else [0]*len(seed['charts']))
        for i in range(f*area,(f+1)*area):
            reason=online[1][i]
            if reason!=6 and not(reason==4 and q['allow_gap']):continue
            if not q['gain_q1000']:out[1][i]=1;continue
            id=next(k+1 for k,c in enumerate(seed['charts']) if c[:2]==[j['ids'][i],j['faces'][i]])
            m=models[id-1];out[1][i]=m[0];out[4][i]=m[5]
            if m[5]:
                out[5][i]=math.floor(1e6*m[6]/(3*m[5])+.5);out[6][i]=math.floor(1e6*m[7]/(3*m[5])+.5)
            if m[0]!=7:continue
            xyz=j['chart'][3*i:3*i+3];local_count,src,last=local(m[1],xyz,q['radius_q1000']/1000)
            out[3][i]=local_count;out[1][i]=5
            if local_count<q['min_local_frames']:continue
            if f-last>q['max_gap']:out[1][i]=4;continue
            x,y=project(xyz,seed['charts'][id-1][2])
            col=pred(m[2],x,y,f,m[4]);anchor=pred(m[3],x,y,m[4],m[4])
            if not bounded(m[2],x,y,f,m[4],q['max_slope_q1000']/1000) or any(a<0 or a>1 or abs(b-a)>q['max_delta_q1000']/1000 for a,b in zip(anchor,col)):
                out[1][i]=9;continue
            vals=[evalc(j['curves'][9*i+3*c:9*i+3*c+3],col[c]) for c in range(3)]
            old=online[0][3*i:3*i+3]
            if min(vals)<0 or (q['gain_q1000']<1000 and 255 in old):out[1][i]=10;continue
            if q['gain_q1000']<1000:
                for c,v in enumerate(vals):
                    x=(old[c]/255)**2;b=x/((1-x)*j['exposure']);vals[c]=b+q['gain_q1000']*(v-b)/1000
            out[0][3*i:3*i+3]=[display(v,j['exposure']) for v in vals]
            out[1][i]=8 if reason==4 else 7;out[2][i]=src
    counts=[out[1][f*area:(f+1)*area].count(k) for f in range(t) for k in range(11)]
    meta=dict(schema='nex-material-joint-spacetime/1',charts=len(seed['charts']),counts=counts,model_status=status,online=report)
    return out,online,meta
