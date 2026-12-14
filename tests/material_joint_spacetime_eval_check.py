"""Run all inference without truth files, then verify the independent four-way evaluator."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from material_joint_spacetime_fixture import fixture
from material_joint_spacetime_eval_oracle import scores

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,rgb,truth,obs,elig,seed,p,u,v=fixture()
    w,h,t=j['width'],j['height'],j['frames'];area=w*h;routes=[]
    point=dict(gain_q1000=1000,radius_q1000=200,lookback=5,min_frames=3,max_gap=2,max_slope_q1000=100,max_validation_error_q1000=35,min_gain_sse_q1000000=100,allow_gap=0,max_forecast_delta_q1000=200)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for name,data in (('mesh-transfer.json',j),('patch-chart-map.json',seed),('causal-chart-policy.json',p),('online-chart-policy.json',u),('joint-spacetime-policy.json',v),('temporal-trend-policy.json',point)):
            (d/name).write_text(json.dumps(data))
        def emit(prefix,values,packed=False):
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'{prefix}{f:03}.png',w,h,depth(values[lo:hi]) if packed else values[3*lo:3*hi])
        def gather(prefix):
            return list(b''.join(read(d/f'{prefix}{f:03}.png',w,h) for f in range(t)))
        def codes(prefix):
            raw=gather(prefix);return [65536*raw[i]+256*raw[i+1]+raw[i+2] for i in range(0,len(raw),3)]
        emit('candidate_',rgb)
        for f in range(t):
            lo,hi=f*area,(f+1)*area
            write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in obs[lo:hi]]))
            write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in elig[lo:hi]]))
        report=d/'joint-spacetime-eval.json';tool='creator_material_joint_spacetime_eval.nex';args=(1,5,200,1500,200)
        for route in ((a.route,) if a.route else ('run','interpret')):
            report.unlink(missing_ok=True)
            for f in range(t):(d/f'truth_{f:03}.png').unlink(missing_ok=True)
            for runner in ('creator_material_online_chart.nex','creator_material_temporal_trend.nex','creator_material_joint_spacetime.nex'):
                q=run(exe,route,runner,d,0);assert q.returncode==0,q.stderr
            assert not list(d.glob('truth_*.png'))
            images=[rgb,gather('online-frame_'),gather('trend-frame_'),gather('joint-frame_')]
            point_status=codes('trend-reason_');joint_status=codes('joint-reason_');source=codes('joint-source_')
            emit('truth_',truth)
            image,temporal=scores(j,truth,images,elig,point_status,joint_status,1,5,.2)
            expected=dict(schema='nex-material-joint-spacetime-eval/1',begin_frame=1,end_frame=5,image=image,temporal=temporal)
            q=run(exe,route,tool,d,-1,*args);assert q.returncode==0 and not report.exists(),q.stderr
            q=run(exe,route,tool,d,0,*args);assert q.returncode==0,q.stderr
            raw=report.read_bytes();assert json.loads(raw)==expected
            assert image[0]==sum(elig) and sum(image[5*k] for k in range(1,5))==image[0]
            assert image[10]>=2 and image[14]<image[13] # joint-only includes the unobserved centers
            assert temporal[0]==area
            i=next(i for i,x in enumerate(joint_status) if x==7)
            for bad in (0,i+1,source[i]+4):
                invalid=source[:];invalid[i]=bad;emit('joint-source_',invalid,True)
                q=run(exe,route,tool,d,0,*args);assert q.returncode!=0 and report.read_bytes()==raw
            emit('joint-source_',source,True)
            i=next(i for i,x in enumerate(joint_status) if x not in (7,8))
            corrupt=images[-1][:];corrupt[3*i]=(corrupt[3*i]+1)%256;emit('joint-frame_',corrupt)
            q=run(exe,route,tool,d,0,*args);assert q.returncode!=0 and report.read_bytes()==raw
            emit('joint-frame_',images[-1])
            routes.append(raw)
            print(route,'all/common/joint-only/point-only/neither [count, candidate, online, point, joint SSE]',[image[i:i+5] for i in range(0,25,5)],'change',[temporal[i:i+5] for i in range(0,25,5)],flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS joint comparison: held image/change scores, matched domains, truth excluded from inference, provenance refusal')
if __name__=='__main__':main()
