"""Independent synthetic mesh-transfer sequence, causal inverse and projection oracle."""
import math
from mesh_transfer_check import inverse,display,evalc
from material_patches_oracle import fit
from material_residual_fit_check import oracle_fit
from material_seam_cross_oracle import solve_cross
from material_heldout_eval_check import point

def fixture():
    w,h,t=4,2,4;area=w*h
    chart1=[(x,y,0) for y in (-1,1) for x in (-1,1)]
    chart2=[(x,0,z) for z in (-1,1) for x in (-1,1)]
    past=[(1,1,p) for p in chart1]+[(1,2,p) for p in chart2]
    hidden=[(0,0,(0,0,0))]*7+[(1,3,(0,0,0))]
    visible=[(1,1,chart1[0]),(1,1,(0,0,0)),(1,1,(0,0,1)),(1,3,(0,0,0)),
             (1,2,(0,0,0)),(1,2,chart2[-1]),(0,0,(0,0,0)),(1,1,chart1[-1])]
    rows=past+hidden+visible+past
    j=dict(schema='nex-mesh-transfer/1',width=w,height=h,frames=t,exposure=1,ids=[],faces=[],chart=[],curves=[])
    rgb=[];obs=[];eligible=[]
    for i,(obj,face,p) in enumerate(rows):
        f=i//area;j['ids'].append(obj);j['faces'].append(face);j['chart'].extend(p)
        obs.append(int(f==0));eligible.append(int(f>0))
        for c in range(3):
            k=(.02*(f+1),.5+.25*f+.1*c,.02);j['curves'].extend(k)
            color=((.25,.4,.55) if face==1 else (.65,.3,.15))[c]+.04*p[0]
            rgb.append(display(evalc(k,color),1) if f==0 else (255 if i==23 and c==0 else 80+10*c))
    m=dict(schema='nex-material-chart-map/1',before_frame=1,horizon=1,charts=[[1,1,0],[1,2,1]],sample_sources=list(range(1,9)))
    policy=dict(end_frame=3,radius_q1000=1500,min_neighbors=1,min_mass_q1000=100,min_count=1,blend_q1000=1000,max_variance_q1000000=1000000,fallback=1,coarse=2,levels=2,residual_steps=4,residual_rate_q1000=500,seam_steps=0,seam_rate_q1000=500,seam_strength_q1000=0)
    seams=dict(schema='nex-material-seams/1',ids=[1,2],xy_q1000=[1000,-1000,-1000,-1000],weight_q1000=[1000])
    return j,rgb,obs,eligible,m,policy,seams

def project(p,axis):
    return (p[0],p[1]) if axis==0 else (p[0],p[2]) if axis==1 else (p[1],p[2])

def sample_rows(j,rgb,m,p):
    area=j['width']*j['height'];samples=dict(side=p['coarse'],charts=len(m['charts']),ids=[],xy_q1000=[],rgb_q1000=[],weight_q1000=[])
    for at in (x-1 for x in m['sample_sources']):
        id=next(k+1 for k,r in enumerate(m['charts']) if r[:2]==[j['ids'][at],j['faces'][at]])
        samples['ids'].append(id)
        pos=[math.floor(1000*v+.5) for v in j['chart'][3*at:3*at+3]]
        samples['xy_q1000'].extend(project(pos,m['charts'][id-1][2]))
        for c in range(3):
            k=j['curves'][9*at+3*c:9*at+3*c+3];v,ok=inverse(k,rgb[3*at+c],j['exposure']);assert ok
            samples['rgb_q1000'].append(math.floor(v*1000+.5))
        samples['weight_q1000'].append(math.floor(1000/(m['before_frame']-at//area)+.5))
    return samples

def train(j,rgb,m,p,seams):
    samples=sample_rows(j,rgb,m,p)
    side=p['coarse'];models=[]
    for _ in range(p['levels']):
        base=fit(dict(samples,side=side))
        model,_=oracle_fit(base,samples,p['residual_steps'],p['residual_rate_q1000']/1000)
        models.append(model);side=2*side-1
    same=mixed=0
    if p['seam_steps'] and p['seam_strength_q1000']:
        models,_,same,mixed=solve_cross(models,seams,p['seam_steps'],p['seam_rate_q1000']/1000,p['seam_strength_q1000']/1000,p['min_mass_q1000']/1000,p['min_count'],p['max_variance_q1000000']/1000000)
    return samples,models,same,mixed

def oracle(j,rgb,eligible,m,p,models):
    area=j['width']*j['height'];n=area*j['frames'];out=list(rgb);reason=[0]*n;chart=[0]*n;level=[0]*n;source=[0]*n;support=[0]*n
    for i in range(n):
        if not eligible[i]:continue
        f=i//area
        if not m['before_frame']<=f<p['end_frame']:reason[i]=1;continue
        id=next((k+1 for k,r in enumerate(m['charts']) if r[:2]==[j['ids'][i],j['faces'][i]]),0)
        if not id:reason[i]=2;continue
        if not p['blend_q1000']:reason[i]=7;continue
        v=j['chart'][3*i:3*i+3];candidates=[]
        for at in (x-1 for x in m['sample_sources']):
            if (j['ids'][at],j['faces'][at])!=(j['ids'][i],j['faces'][i]):continue
            d=sum((a-b)**2 for a,b in zip(v,j['chart'][3*at:3*at+3]))
            if d<(p['radius_q1000']/1000)**2:candidates.append((d,at+1))
        if len(candidates)<p['min_neighbors']:reason[i]=3;continue
        x,y=project(v,m['charts'][id-1][2]);selected=-1;pred=None
        for k in (range(len(models)-1,-1,-1) if p['fallback'] else (len(models)-1,)):
            pred=point(models[k],id,x,y,p['min_mass_q1000']/1000,p['min_count'],p['max_variance_q1000000']/1000000)
            if pred is not None:selected=k;break
        if selected<0:reason[i]=4;continue
        if p['blend_q1000']<1000 and 255 in rgb[3*i:3*i+3]:reason[i]=5;continue
        vals=[evalc(j['curves'][9*i+3*c:9*i+3*c+3],max(0,min(1,pred[c]))) for c in range(3)]
        if min(vals)<0:reason[i]=8;continue
        if p['blend_q1000']<1000:
            for c,val in enumerate(vals):
                q=(rgb[3*i+c]/255)**2;base=q/((1-q)*j['exposure'])
                vals[c]=base+(val-base)*p['blend_q1000']/1000
        out[3*i:3*i+3]=[display(v,j['exposure']) for v in vals]
        reason[i]=6;chart[i]=id;level[i]=selected+1;source[i]=min(candidates)[1];support[i]=len(candidates)
    counts=[sum(v==k for v in reason[f*area:(f+1)*area]) for f in range(j['frames']) for k in range(9)]
    return out,reason,chart,level,source,support,counts
