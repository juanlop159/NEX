"""Real NEX causal chart reconstruction; independent fit, RGB and diagnostics."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from material_causal_chart_oracle import fixture,train,oracle

PREFIXES=('chart-frame_','chart-reason_','chart-id_','chart-level_','chart-source_','chart-support_')
META=('causal-chart-samples.json','causal-chart-pyramid.json','causal-chart-report.json')
TOOL='creator_material_causal_chart.nex'

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);j,rgb,obs,eligible,m,p,seams=fixture()
    w,h,t=j['width'],j['height'],j['frames'];area=w*h
    allnames=[f'{prefix}{f:03}.png' for f in range(t) for prefix in PREFIXES]
    routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);desc=d/'mesh-transfer.json';mp=d/'patch-chart-map.json';pol=d/'causal-chart-policy.json'
        desc.write_text(json.dumps(j));mp.write_text(json.dumps(m));(d/'material-seams.json').write_text(json.dumps(seams))
        def inputs(colors,seen,elig):
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,colors[3*lo:3*hi])
                write(d/f'observed_{f:03}.png',w,h,gray([255*v for v in seen[lo:hi]]))
                write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in elig[lo:hi]]))
        def clear():
            for name in allnames+list(META):(d/name).unlink(missing_ok=True)
        def check(job,colors,elig,settings):
            samples,models,same,mixed=train(job,colors,m,settings,seams)
            want=oracle(job,colors,elig,m,settings,models)
            assert json.loads((d/META[0]).read_bytes())==samples
            ck=json.loads((d/META[1]).read_bytes());assert ck['schema']=='nex-material-pyramid/1' and len(ck['levels'])==len(models)
            for got,expect in zip(ck['levels'],models):
                for k in ('side','charts','count'):assert got[k]==expect[k]
                for k in ('mass','rgb','variance'):
                    assert len(got[k])==len(expect[k]) and all(abs(a-b)<1e-10 for a,b in zip(got[k],expect[k])),k
            report=json.loads((d/META[2]).read_bytes())
            assert report==dict(schema='nex-material-causal-chart/1',before_frame=m['before_frame'],end_frame=settings['end_frame'],samples=len(m['sample_sources']),same_seams=same,mixed_seams=mixed,reason_counts=want[6])
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                got=read(d/f'chart-frame_{f:03}.png',w,h);assert got==bytes(want[0][3*lo:3*hi]),(f,got,want[0][3*lo:3*hi])
                for k,prefix in enumerate(PREFIXES[1:],1):
                    assert read(d/f'{prefix}{f:03}.png',w,h)==depth(want[k][lo:hi]),(f,prefix)
            return want
        for route in ((a.route,) if a.route else ('run','interpret')):
            desc.write_text(json.dumps(j));mp.write_text(json.dumps(m));inputs(rgb,obs,eligible);pol.write_text(json.dumps(p));clear()
            q=run(exe,route,TOOL,d,-1);assert q.returncode==0 and not any((d/name).exists() for name in allnames+list(META)),q.stderr
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            want=check(j,rgb,eligible,p)
            assert want[1][16:24]==[6,6,3,2,6,6,2,6] and want[2][16:24]==[1,1,0,0,2,2,0,1]
            assert want[3][16:24]==[2,1,0,0,1,2,0,2]
            assert want[1][8:16]==[2]*8 and want[1][24:32]==[1]*8
            frozen=[(d/name).read_bytes() for name in allnames+list(META)]
            clear()
            q=run(exe,route,TOOL,d,3);assert q.returncode==0,q.stderr
            assert sum((d/name).exists() for name in allnames)==6 and not any((d/name).exists() for name in META)
            assert [(d/name).read_bytes() for name in allnames[12:18]]==frozen[12:18]
            clear()
            # Mutating all post-cut candidates and labels cannot influence the historical fit or earlier frames.
            changed=rgb[:3*24]+[255-x for x in rgb[3*24:]];changed_obs=obs[:24]+[1]*8;changed_elig=eligible[:24]+[0]*8
            inputs(changed,changed_obs,changed_elig)
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            check(j,changed,changed_elig,p)
            assert [(d/name).read_bytes() for name in allnames[:18]]==frozen[:18]
            assert [(d/name).read_bytes() for name in META[:2]]==frozen[-3:-1]
            # Full HDR replacement uses no target RGB on accepted pixels, even within the active interval.
            active_changed=rgb[:3*16]+[255-v for v in rgb[3*16:3*24]]+rgb[3*24:]
            inputs(active_changed,obs,eligible)
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            changed_result=check(j,active_changed,eligible,p)
            assert [(d/name).read_bytes() for name in META[:2]]==frozen[-3:-1]
            assert changed_result[1:6]==want[1:6]
            for i in range(16,24):
                if want[1][i]==6:assert changed_result[0][3*i:3*i+3]==want[0][3*i:3*i+3]
                else:assert changed_result[0][3*i:3*i+3]==active_changed[3*i:3*i+3]
            inputs(rgb,obs,eligible)
            for settings in (dict(p,blend_q1000=0),dict(p,blend_q1000=500),dict(p,fallback=0),dict(p,seam_steps=4,seam_strength_q1000=4000)):
                pol.write_text(json.dumps(settings));q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
                result=check(j,rgb,eligible,settings)
                if settings['blend_q1000']==0:assert result[0]==rgb
                if settings['blend_q1000']==500:assert result[1][23]==5
                if settings['fallback']==0:assert result[1][17]==result[1][20]==4
            # A negative target response is refused before any channel is written.
            badjob=dict(j,curves=j['curves'][:]);badjob['curves'][9*16:9*16+3]=[-1,0,0]
            desc.write_text(json.dumps(badjob));pol.write_text(json.dumps(p))
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            assert check(badjob,rgb,eligible,p)[1][16]==8
            desc.write_text(json.dumps(j));q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            assert [(d/name).read_bytes() for name in allnames+list(META)]==frozen
            for bad in (dict(m,sample_sources=m['sample_sources'][:-1]+[9]),dict(m,sample_sources=[2,1]+m['sample_sources'][2:]),dict(m,charts=[[1,1,0],[1,1,1]])):
                mp.write_text(json.dumps(bad));q=run(exe,route,TOOL,d,0);assert q.returncode!=0
                assert [(d/name).read_bytes() for name in allnames+list(META)]==frozen
            mp.write_text(json.dumps(m));inputs(rgb,[0]+obs[1:],eligible)
            q=run(exe,route,TOOL,d,0);assert q.returncode!=0
            assert [(d/name).read_bytes() for name in allnames+list(META)]==frozen
            inputs(rgb,obs,eligible);pol.write_text(json.dumps(dict(p,end_frame=1)))
            q=run(exe,route,TOOL,d,0);assert q.returncode!=0
            assert [(d/name).read_bytes() for name in allnames+list(META)]==frozen
            routes.append(frozen)
        if not a.route:assert routes[0]==routes[1]
    print('PASS causal charts: historical fit, 4-frame occlusion/reappearance/cut, 24 PNGs per route, strict and blend controls, immutable checkpoints')
if __name__=='__main__':main()
