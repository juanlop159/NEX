"""Actual NEX temporal predictor against a separate history and rendering oracle."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from material_temporal_fixture import fixture
from material_temporal_oracle import temporal

TOOL='creator_material_temporal_trend.nex'
PREFIXES=('trend-frame_','trend-reason_','trend-source_','trend-count_','trend-validation-base_','trend-validation-fit_')

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,rgb,truth,obs,eligible,seed,p,u,v=fixture();w,h,t=j['width'],j['height'],j['frames'];area=w*h
    names=[f'{prefix}{f:03}.png' for f in range(t) for prefix in PREFIXES];routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'mesh-transfer.json').write_text(json.dumps(j))
        (d/'patch-chart-map.json').write_text(json.dumps(seed));(d/'online-chart-policy.json').write_text(json.dumps(u))
        pol=d/'causal-chart-policy.json';tr=d/'temporal-trend-policy.json';rep=d/'temporal-trend-report.json'
        def inputs(colors,seen,elig):
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,colors[3*lo:3*hi])
                write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in seen[lo:hi]]))
                write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in elig[lo:hi]]))
        def clear():
            for n in names:(d/n).unlink(missing_ok=True)
            rep.unlink(missing_ok=True)
        def files():return [(d/n).read_bytes() for n in names]+[rep.read_bytes()]
        def check(colors,seen,elig,settings,trend):
            result,online,meta=temporal(j,colors,seen,elig,seed,settings,u,trend)
            assert json.loads(rep.read_bytes())==meta
            actual=[]
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                for k,prefix in enumerate(PREFIXES):
                    got=read(d/f'{prefix}{f:03}.png',w,h)
                    want=bytes(result[0][3*lo:3*hi]) if k==0 else depth(result[k][lo:hi])
                    if k==0:
                        actual.extend(got);assert all(abs(a-b)<=1 for a,b in zip(got,want)),(f,k)
                    else:assert got==want,(f,k,got,want)
            for i,src in enumerate(result[2]):
                if src:
                    assert result[1][i] in (7,8) and src in meta['online']['frame_sources'][i//area] and (src-1)//area<i//area and seen[src-1]
                if result[1][i] not in (7,8):assert result[0][3*i:3*i+3]==online[0][3*i:3*i+3]
            return result,online,meta,actual
        for route in ((a.route,) if a.route else ('run','interpret')):
            inputs(rgb,obs,eligible);pol.write_text(json.dumps(p));tr.write_text(json.dumps(v));clear()
            q=run(exe,route,TOOL,d,-1);assert q.returncode==0 and not rep.exists() and not any((d/n).exists() for n in names),q.stderr
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            result,online,meta,actual=check(rgb,obs,eligible,p,v)
            assert result[1][36:48]==[7,7,7,2]+[5]*8
            assert result[1][48:60]==[7]*4+[5]*8 and result[1][60:72]==[0]*12
            assert meta['online']['refits']==3 and meta['online']['memory_sizes']==[0,12,24,36,36,0]
            indices=[i for i,r in enumerate(result[1]) if r==7]
            assert len(indices)==7
            def sse(data):return sum((data[3*i+c]-truth[3*i+c])**2 for i in indices for c in range(3))
            q=run(exe,route,'creator_material_online_chart.nex',d,0);assert q.returncode==0,q.stderr
            base=b''.join(read(d/f'online-frame_{f:03}.png',w,h) for f in range(t))
            assert sse(actual)<sse(base)
            for i,r in enumerate(result[1]):
                if r not in (7,8):assert actual[3*i:3*i+3]==list(base[3*i:3*i+3])
            frozen=files();clear()
            q=run(exe,route,TOOL,d,4);assert q.returncode==0 and not rep.exists(),q.stderr
            assert sum((d/n).exists() for n in names)==6 and [(d/n).read_bytes() for n in names[18:24]]==frozen[18:24]
            clear()
            changed=rgb[:3*48]+[255-x for x in rgb[3*48:]];changedobs=obs[:48]+[1]*24;changedelig=eligible[:48]+[0]*24
            inputs(changed,changedobs,changedelig)
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            check(changed,changedobs,changedelig,p,v)
            assert files()[:24]==frozen[:24]
            inputs(rgb,obs,eligible)
            for settings,trend in ((p,dict(v,gain_q1000=0)),(p,dict(v,max_gap=1)),(p,dict(v,gain_q1000=500)),(dict(p,min_mass_q1000=1024000),dict(v,allow_gap=1)),(dict(p,min_mass_q1000=1024000),v)):
                pol.write_text(json.dumps(settings));tr.write_text(json.dumps(trend))
                q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
                got,_,_,render=check(rgb,obs,eligible,settings,trend)
                if trend['gain_q1000']==0:assert bytes(render)==base
                if trend['max_gap']==1:assert got[1][48:52]==[3]*4
                if settings['min_mass_q1000']==1024000:
                    assert got[1][36:39]==([8]*3 if trend['allow_gap'] else [0]*3)
            pol.write_text(json.dumps(p));tr.write_text(json.dumps(v))
            q=run(exe,route,TOOL,d,0);assert q.returncode==0 and files()==frozen,q.stderr
            for bad in (dict(v,lookback=2),dict(v,min_frames=8),dict(v,max_gap=7),dict(v,radius_q1000=0)):
                tr.write_text(json.dumps(bad));q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            tr.write_text(json.dumps(v));pol.write_text(json.dumps(dict(p,blend_q1000=500)))
            q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            pol.write_text(json.dumps(p));routes.append(frozen)
            print(route,'matched forecast pixels',len(indices),'RGB8 SSE online/trend',sse(base),sse(actual),flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS causal material trends: forecast vs persistence, static/reversal refusal, gap control, preview and future invariance')
if __name__=='__main__':main()
