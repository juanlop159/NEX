"""Three material sequences: linear change, persistence, and nonlinear reversal."""
from mesh_transfer_check import display,evalc
def fixture():
    w,h,t=4,3,6;area=w*h
    corners=[(-1,-1,0),(1,-1,0),(-1,1,0),(1,1,0)]
    j=dict(schema='nex-mesh-transfer/1',width=w,height=h,frames=t,exposure=1,ids=[],faces=[],chart=[],curves=[])
    rgb=[];truth=[];obs=[];eligible=[]
    for f in range(t):
        for face in (1,2,3):
            for k,p in enumerate(corners):
                if f==3 and face==1 and k==3:p=(0,0,0)
                j['ids'].append(face);j['faces'].append(1);j['chart'].extend(p)
                obs.append(int(f<3));eligible.append(int(f>=3))
                for c in range(3):
                    curve=(.02,.5+.1*c,.02) if face==2 else (.02*(f+1),.5+.1*c+.07*f,.02)
                    j['curves'].extend(curve)
                    base=(.25,.35,.45)[c]+.025*p[0]
                    delta=.045*f if face==1 else 0 if face==2 else (0,.04,-.04,.07,-.02,.03)[f]
                    val=display(evalc(curve,base+delta),1)
                    truth.append(val);rgb.append(val if f<3 else 80+10*c)
    seed=dict(schema='nex-material-chart-map/1',before_frame=1,horizon=1,charts=[[1,1,0],[2,1,0],[3,1,0]],sample_sources=list(range(1,area+1)))
    p=dict(end_frame=5,radius_q1000=1500,min_neighbors=1,min_mass_q1000=100,min_count=1,blend_q1000=1000,max_variance_q1000000=1000000,fallback=1,coarse=2,levels=2,residual_steps=2,residual_rate_q1000=500,seam_steps=0,seam_rate_q1000=500,seam_strength_q1000=0)
    u=dict(learn=1,cap_per_chart=16,max_add_per_chart_frame=4,consistency_radius_q1000=200,max_delta_q1000=250,admit_novel=0,replace_nearest=0)
    v=dict(gain_q1000=1000,radius_q1000=200,lookback=5,min_frames=3,max_gap=2,max_slope_q1000=100,max_validation_error_q1000=30,min_gain_sse_q1000000=100,allow_gap=0,max_forecast_delta_q1000=200)
    return j,rgb,truth,obs,eligible,seed,p,u,v
