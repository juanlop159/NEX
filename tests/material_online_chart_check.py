"""Exercise online chart memory against the independent oracle in both hosted routes."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from material_online_fixture import fixture
from material_online_oracle import solve
from mesh_transfer_check import display,evalc

TOOL='creator_material_online_chart.nex'
PREFIXES=('online-frame_','online-reason_','online-id_','online-level_','online-source_','online-support_','online-update_','online-evicted_')
META=('online-chart-samples.json','online-chart-pyramid.json','online-chart-report.json')

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,rgb,obs,elig,seed,p,u=fixture()
    w,h,t=j['width'],j['height'],j['frames'];area=w*h
    names=[f'{x}{f:03}.png' for f in range(t) for x in PREFIXES];routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'mesh-transfer.json').write_text(json.dumps(j));mp=d/'patch-chart-map.json';mp.write_text(json.dumps(seed))
        pol=d/'causal-chart-policy.json';up=d/'online-chart-policy.json'
        def inputs(colors,seen,eligible):
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,colors[3*lo:3*hi])
                write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in seen[lo:hi]]))
                write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in eligible[lo:hi]]))
        def clear():
            for name in names+list(META):(d/name).unlink(missing_ok=True)
        def files():return [(d/name).read_bytes() for name in names+list(META)]
        def check(colors,seen,eligible,settings):
            out,samples,models,report=solve(j,colors,seen,eligible,seed,p,settings)
            assert json.loads((d/META[0]).read_bytes())==samples
            ck=json.loads((d/META[1]).read_bytes())
            assert ck['schema']=='nex-material-pyramid/1' and len(ck['levels'])==len(models)
            for got,want in zip(ck['levels'],models):
                for key in ('side','charts','count'):assert got[key]==want[key]
                for key in ('mass','rgb','variance'):
                    assert len(got[key])==len(want[key]) and all(abs(a-b)<1e-10 for a,b in zip(got[key],want[key])),key
            assert json.loads((d/META[2]).read_bytes())==report
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                for k,prefix in enumerate(PREFIXES):
                    actual=read(d/f'{prefix}{f:03}.png',w,h)
                    want=bytes(out[0][3*lo:3*hi]) if k==0 else depth(out[k][lo:hi])
                    if k==0:
                        assert all(abs(a-b)<=1 for a,b in zip(actual,want)),(f,k)
                        for i in range(lo,hi):
                            if out[1][i]!=6:assert actual[3*(i-lo):3*(i-lo)+3]==bytes(colors[3*i:3*i+3])
                    else:assert actual==want,(f,k)
            for i,src in enumerate(out[4]):
                if src:assert src in report['frame_sources'][i//area] and (src-1)//area<i//area and seen[src-1]
            return out,report
        for route in ((a.route,) if a.route else ('run','interpret')):
            inputs(rgb,obs,elig);pol.write_text(json.dumps(p));up.write_text(json.dumps(u));clear()
            q=run(exe,route,TOOL,d,-1);assert q.returncode==0 and not any((d/name).exists() for name in names+list(META)),q.stderr
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            out,report=check(rgb,obs,elig,u)
            assert out[6][8:16]==[7,11,4,9,3,2,0,0]
            assert out[6][24:32]==[0,0,0,7,8,0,0,0]
            assert out[6][32:40]==[0,11,8,4,0,0,0,0]
            assert out[7][9]==1 and out[7][33]==5
            assert out[3][14]==1 and out[3][24]==2 and out[3][26]==1 and out[3][32]==2
            assert report['memory_sizes']==[0,8,9,9,10,0]
            assert report['final_sources']==[2,3,4,9,10,6,7,8,28,34] and report['refits']==4
            frozen=files();clear()
            q=run(exe,route,TOOL,d,4);assert q.returncode==0,q.stderr
            assert sum((d/name).exists() for name in names)==8 and not any((d/name).exists() for name in META)
            assert [(d/name).read_bytes() for name in names[24:32]]==frozen[24:32];clear()
            # Change only frame 4 and later, including observation labels. Earlier outputs must not change.
            future=rgb[:3*32]+[255-v for v in rgb[3*32:]];future_obs=obs[:32]+[0]*16;future_elig=elig[:32]+[1]*16
            inputs(future,future_obs,future_elig)
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            _,changed=check(future,future_obs,future_elig,u)
            assert files()[:32]==frozen[:32] and changed['frame_sources'][:4]==report['frame_sources'][:4]
            inputs(rgb,obs,elig)
            # Learning disabled is exactly the previous frozen reconstruction.
            off=dict(u,learn=0);up.write_text(json.dumps(off))
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            _,disabled=check(rgb,obs,elig,off);assert disabled['refits']==1
            q=run(exe,route,'creator_material_causal_chart.nex',d,0);assert q.returncode==0,q.stderr
            for f in range(t):
                for x,y in zip(PREFIXES[:6],('chart-frame_','chart-reason_','chart-id_','chart-level_','chart-source_','chart-support_')):
                    assert (d/f'{x}{f:03}.png').read_bytes()==(d/f'{y}{f:03}.png').read_bytes()
            assert (d/META[1]).read_bytes()==(d/'causal-chart-pyramid.json').read_bytes()
            for settings in (dict(u,admit_novel=0),dict(u,replace_nearest=0)):
                up.write_text(json.dumps(settings));q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
                result,_=check(rgb,obs,elig,settings)
                if not settings['admit_novel']:assert result[6][8]==5
                if not settings['replace_nearest']:assert result[6][9]==8
            # Two novel observations at the same position disagree; later one cannot enter memory.
            conflicting=rgb[:]
            for c in range(3):conflicting[3*28+c]=display(evalc(j['curves'][9*28+3*c:9*28+3*c+3],.9),j['exposure'])
            settings=dict(u,cap_per_chart=6,max_add_per_chart_frame=3)
            inputs(conflicting,obs,elig);up.write_text(json.dumps(settings))
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            result,state=check(conflicting,obs,elig,settings)
            assert result[6][27]==7 and result[6][28]==12 and 29 not in state['final_sources']
            inputs(rgb,obs,elig)
            up.write_text(json.dumps(u));q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr;assert files()==frozen
            for bad in (dict(u,cap_per_chart=3),dict(u,max_delta_q1000=1001),dict(u,consistency_radius_q1000=0)):
                up.write_text(json.dumps(bad));q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            up.write_text(json.dumps(u));pol.write_text(json.dumps(dict(p,seam_steps=1,seam_strength_q1000=1000)))
            q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            pol.write_text(json.dumps(p));inputs(rgb,[0]+obs[1:],elig)
            q=run(exe,route,TOOL,d,0);assert q.returncode!=0 and files()==frozen
            routes.append(frozen)
        if not a.route:assert routes[0]==routes[1]
    print('PASS online charts: six frames, 48 PNGs/route, frozen-frame causality, conflict and eviction controls, exact disabled baseline')
if __name__=='__main__':main()
