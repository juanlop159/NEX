"""Independent online-memory fixture with novelty, conflicts, capacity and cuts."""
from mesh_transfer_check import display,evalc,inverse
import math

def fixture():
    a=(-1,-1,0);b=(1,-1,0);c=(-1,1,0);d=(1,1,0);o=(0,0,0)
    e=(-1,0,-1);g=(1,0,-1);h=(-1,0,1);k=(1,0,1)
    # Row: object, face, point, kind (observed/eligible/background), variant.
    def r(face,p,kind='e',variant='normal'):return (1,face,p,kind,variant)
    bg=(0,0,o,'e','normal')
    rows=[
        [r(1,p,'o') for p in (a,b,c,d)]+[r(2,p,'o') for p in (e,g,h,k)],
        [r(1,o,'o'),r(1,a,'o'),r(1,b,'o','conflict'),r(1,c,'o'),
         r(2,o,'o','weak'),r(3,o,'o'),r(1,o),r(2,o)],
        [bg]*8,
        [r(1,o),r(1,a),r(2,o),r(2,o,'o'),r(2,o,'o'),r(1,b),bg,r(1,d)],
        [r(2,o),r(2,e,'o'),r(2,e,'o'),r(1,b,'o','conflict'),r(1,o),r(2,k),bg,r(1,d)],
        [r(1,a,'o'),r(2,e,'o'),r(1,o),r(2,o),bg,bg,bg,bg],
    ]
    w,h,t=4,2,len(rows);j=dict(schema='nex-mesh-transfer/1',width=w,height=h,frames=t,exposure=1,ids=[],faces=[],chart=[],curves=[])
    rgb=[];obs=[];elig=[]
    for f,frame in enumerate(rows):
        for obj,face,p,kind,variant in frame:
            j['ids'].append(obj);j['faces'].append(face);j['chart'].extend(p)
            obs.append(int(kind=='o'));elig.append(int(kind=='e'))
            for c in range(3):
                curve=(.02*(f+1),.5+.125*f+.1*c,.02)
                if variant=='weak':curve=(.02,.001,0)
                j['curves'].extend(curve)
                col=((.25,.4,.45) if face==1 else (.55,.35,.25))[c]+.04*p[0]
                if variant=='conflict':col+=.4
                rgb.append(display(evalc(curve,col),1) if kind=='o' else 80+10*c)
    seed=dict(schema='nex-material-chart-map/1',before_frame=1,horizon=1,charts=[[1,1,0],[1,2,1]],sample_sources=list(range(1,9)))
    p=dict(end_frame=5,radius_q1000=1500,min_neighbors=1,min_mass_q1000=100,min_count=1,blend_q1000=1000,max_variance_q1000000=1000000,fallback=1,coarse=2,levels=2,residual_steps=2,residual_rate_q1000=500,seam_steps=0,seam_rate_q1000=500,seam_strength_q1000=0)
    u=dict(learn=1,cap_per_chart=5,max_add_per_chart_frame=2,consistency_radius_q1000=250,max_delta_q1000=80,admit_novel=1,replace_nearest=1)
    return j,rgb,obs,elig,seed,p,u

def chart(j,seed,i):
    return next((k+1 for k,r in enumerate(seed['charts']) if r[:2]==[j['ids'][i],j['faces'][i]]),0)

def albedo(j,rgb,i):
    q=[inverse(j['curves'][9*i+3*c:9*i+3*c+3],rgb[3*i+c],j['exposure']) for c in range(3)]
    return [math.floor(v*1000+.5) for v,_ in q] if all(ok for _,ok in q) else None

def dist(j,i,k):
    return sum((a-b)**2 for a,b in zip(j['chart'][3*i:3*i+3],j['chart'][3*k:3*k+3]))

def classify(j,rgb,obs,seed,snapshot,i,u):
    if not obs[i]:return 0,0,0
    if not u['learn']:return 10,0,0
    id=chart(j,seed,i)
    if not id:return 2,0,0
    q=albedo(j,rgb,i)
    if q is None:return 3,id,0
    near=[(dist(j,i,k-1),k) for k in snapshot['sample_sources'] if chart(j,seed,k-1)==id and dist(j,i,k-1)<(u['consistency_radius_q1000']/1000)**2]
    if not near:return (7 if u['admit_novel'] else 5),id,0
    old=min(near)[1];ref=albedo(j,rgb,old-1);assert ref is not None
    return (4 if max(abs(a-b) for a,b in zip(q,ref))>u['max_delta_q1000'] else 6),id,old
