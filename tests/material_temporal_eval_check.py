"""End-to-end offline temporal scoring and provenance refusal controls."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from material_temporal_fixture import fixture
from material_temporal_eval_oracle import image_metrics,temporal_metrics

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,rgb,truth,obs,eligible,seed,p,u,v=fixture()
    w,h,t=j['width'],j['height'],j['frames'];area=w*h;outputs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for name,data in (('mesh-transfer.json',j),('patch-chart-map.json',seed),('causal-chart-policy.json',p),('online-chart-policy.json',u),('temporal-trend-policy.json',v)):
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
            write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in eligible[lo:hi]]))
        ev=d/'temporal-trend-eval.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            ev.unlink(missing_ok=True)
            for f in range(t):(d/f'truth_{f:03}.png').unlink(missing_ok=True)
            for tool in ('creator_material_online_chart.nex','creator_material_temporal_trend.nex'):
                q=run(exe,route,tool,d,0);assert q.returncode==0,q.stderr
            assert not list(d.glob('truth_*.png'))
            base=gather('online-frame_');trend=gather('trend-frame_');status=codes('trend-reason_');source=codes('trend-source_')
            emit('truth_',truth)
            image=image_metrics(rgb,base,trend,truth,eligible,status,area,t)
            motion=temporal_metrics(j,rgb,base,trend,truth,eligible,status,.2,1,5)
            expected=dict(schema='nex-material-temporal-eval/1',begin_frame=1,end_frame=5,image=image,temporal=motion)
            q=run(exe,route,'creator_material_temporal_eval.nex',d,-1,1,5,200);assert q.returncode==0 and not ev.exists(),q.stderr
            q=run(exe,route,'creator_material_temporal_eval.nex',d,0,1,5,200);assert q.returncode==0,q.stderr
            raw=ev.read_bytes();assert json.loads(raw)==expected
            assert image[0]==sum(eligible) and image[4]==7 and image[8]==0
            assert motion[0]==11 and motion[4]==3
            i=next(i for i,x in enumerate(status) if x==7)
            for bad in (i+1,0,source[i]+4):
                corrupt=source[:];corrupt[i]=bad;emit('trend-source_',corrupt,True)
                q=run(exe,route,'creator_material_temporal_eval.nex',d,0,1,5,200);assert q.returncode!=0 and ev.read_bytes()==raw
            emit('trend-source_',source,True)
            i=next(i for i,x in enumerate(status) if x not in (7,8))
            corrupt=trend[:];corrupt[3*i]=(corrupt[3*i]+1)%256;emit('trend-frame_',corrupt)
            q=run(exe,route,'creator_material_temporal_eval.nex',d,0,1,5,200);assert q.returncode!=0 and ev.read_bytes()==raw
            emit('trend-frame_',trend)
            outputs.append(raw)
            print(route,'image all/forecast/gap/unchanged',image[:16],'motion all/forecast/unchanged',motion[:12],flush=True)
        if not a.route:assert outputs[0]==outputs[1]
    print('PASS offline temporal evaluation: exact image and change metrics, cut exclusion, source and abstention controls')
if __name__=='__main__':main()
