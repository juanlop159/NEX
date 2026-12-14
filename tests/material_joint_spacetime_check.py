"""NEX joint field, independent oracle and spatial/temporal refusal controls."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from material_joint_spacetime_fixture import fixture
from material_joint_spacetime_oracle import joint

TOOL='creator_material_joint_spacetime.nex'
PREFIXES=('joint-frame_','joint-reason_','joint-source_','joint-local_','joint-validation-count_','joint-validation-base_','joint-validation-fit_')

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,rgb,truth,obs,elig,seed,p,u,v=fixture();w,h,t=j['width'],j['height'],j['frames'];area=w*h
    names=[f'{prefix}{f:03}.png' for f in range(t) for prefix in PREFIXES];routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for name,data in (('mesh-transfer.json',j),('patch-chart-map.json',seed),('online-chart-policy.json',u)):
            (d/name).write_text(json.dumps(data))
        pol=d/'causal-chart-policy.json';jp=d/'joint-spacetime-policy.json';report=d/'joint-spacetime-report.json'
        def inputs(colors,observed,eligible):
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,colors[3*lo:3*hi])
                write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in observed[lo:hi]]))
                write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in eligible[lo:hi]]))
        def clear():
            for n in names:(d/n).unlink(missing_ok=True)
            report.unlink(missing_ok=True)
        def files():return [(d/n).read_bytes() for n in names]+[report.read_bytes()]
        def check(colors,observed,eligible,settings,policy):
            want,online,meta=joint(j,colors,observed,eligible,seed,settings,u,policy)
            assert json.loads(report.read_bytes())==meta
            actual=[]
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                for k,prefix in enumerate(PREFIXES):
                    got=read(d/f'{prefix}{f:03}.png',w,h)
                    if k==0:
                        actual.extend(got);assert all(abs(x-y)<=1 for x,y in zip(got,want[0][3*lo:3*hi])),(f,k)
                    else:
                        assert got==depth(want[k][lo:hi]),(f,k,got,depth(want[k][lo:hi]))
            for i,s in enumerate(want[2]):
                if s:
                    assert want[1][i] in (7,8) and s in meta['online']['frame_sources'][i//area] and (s-1)//area<i//area and observed[s-1]
                else:assert want[1][i] not in (7,8)
            return want,online,meta,actual
        for route in ((a.route,) if a.route else ('run','interpret')):
            inputs(rgb,obs,elig);pol.write_text(json.dumps(p));jp.write_text(json.dumps(v));clear()
            q=run(exe,route,TOOL,d,-1);assert q.returncode==0 and not report.exists() and not any((d/n).exists() for n in names),q.stderr
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            want,online,meta,actual=check(rgb,obs,elig,p,v)
            assert meta['model_status'][12:20]==[7,6,6,3]*2,meta['model_status']
            for f in (3,4):assert want[1][f*area:(f+1)*area]==[7]*4+[6]*8+[3]*4
            assert want[1][5*area:]==[0]*area
            q=run(exe,route,'creator_material_online_chart.nex',d,0);assert q.returncode==0,q.stderr
            base=b''.join(read(d/f'online-frame_{f:03}.png',w,h) for f in range(t))
            accepted=[i for i,x in enumerate(want[1]) if x==7];assert len(accepted)==8
            sse=lambda data,indices:sum((data[3*i+c]-truth[3*i+c])**2 for i in indices for c in range(3))
            assert sse(actual,accepted)<sse(base,accepted)
            for i,r in enumerate(want[1]):
                if r not in (7,8):assert actual[3*i:3*i+3]==list(base[3*i:3*i+3])
            # Compare with the pointwise trend at the two spatial centers with no exact historical sample.
            point=dict(gain_q1000=1000,radius_q1000=200,lookback=5,min_frames=3,max_gap=2,max_slope_q1000=100,max_validation_error_q1000=35,min_gain_sse_q1000000=100,allow_gap=0,max_forecast_delta_q1000=200)
            (d/'temporal-trend-policy.json').write_text(json.dumps(point))
            q=run(exe,route,'creator_material_temporal_trend.nex',d,0);assert q.returncode==0,q.stderr
            trend=b''.join(read(d/f'trend-frame_{f:03}.png',w,h) for f in range(t))
            centers=[f*area+3 for f in (3,4)]
            assert sse(actual,centers)<sse(trend,centers)
            frozen=files();clear()
            q=run(exe,route,TOOL,d,4);assert q.returncode==0 and not report.exists(),q.stderr
            assert sum((d/n).exists() for n in names)==7 and [(d/n).read_bytes() for n in names[21:28]]==frozen[21:28]
            clear()
            changed=rgb[:12*area]+[255-x for x in rgb[12*area:]]
            seen=obs[:4*area]+[1]*(2*area);eligible=elig[:4*area]+[0]*(2*area)
            inputs(changed,seen,eligible)
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            check(changed,seen,eligible,p,v);assert files()[:28]==frozen[:28]
            inputs(rgb,obs,elig)
            variants=((p,dict(v,gain_q1000=0)),(p,dict(v,radius_q1000=200)),(p,dict(v,max_gap=1)),(p,dict(v,gain_q1000=500)),(dict(p,min_mass_q1000=1024000),dict(v,allow_gap=1)))
            for settings,policy in variants:
                pol.write_text(json.dumps(settings));jp.write_text(json.dumps(policy))
                q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
                result,_,_,render=check(rgb,obs,elig,settings,policy)
                if not policy['gain_q1000']:assert bytes(render)==base
                if policy['radius_q1000']==200:assert result[1][3*area+3]==5
                if policy['max_gap']==1:assert result[1][4*area:4*area+4]==[4]*4
                if policy['allow_gap']:assert result[1][3*area:3*area+4]==[8]*4
            pol.write_text(json.dumps(p));jp.write_text(json.dumps(v))
            q=run(exe,route,TOOL,d,0);assert q.returncode==0 and files()==frozen,q.stderr
            for bad in (dict(v,min_points_frame=3),dict(v,min_local_frames=1),dict(v,ridge_q1000000=0),dict(v,max_gap=7)):
                jp.write_text(json.dumps(bad));q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            jp.write_text(json.dumps(v));pol.write_text(json.dumps(dict(p,blend_q1000=500)))
            q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            routes.append(frozen)
            print(route,'common accepted RGB8 SSE online/joint',sse(base,accepted),sse(actual,accepted),'unseen center point/joint',sse(trend,centers),sse(actual,centers),flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS joint space-time field: held whole-frame guard, independent fit, rank refusal, centers, causal prefix and exact disabled baseline')
if __name__=='__main__':main()
