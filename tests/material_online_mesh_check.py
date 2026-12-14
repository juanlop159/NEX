"""Actual mesh sequence: frozen vs online, independently scored after target removal."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from mesh_transfer_check import inverse
from material_online_oracle import solve
from material_online_eval_oracle import compare
from material_online_chart_check import PREFIXES,META,TOOL
ROOT=pathlib.Path(__file__).resolve().parents[1]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True)
    job=json.loads((ROOT/'examples/creator/mesh-transfer.json').read_text());job.update(width=12,height=12,frames=4)
    job['materials'][0]=job['materials'][0][:5]
    w,h,t=12,12,4;area=w*h;n=area*t;routes=[]
    p=dict(end_frame=4,radius_q1000=2000,min_neighbors=1,min_mass_q1000=1,min_count=1,blend_q1000=1000,max_variance_q1000000=1000000,fallback=1,coarse=2,levels=2,residual_steps=2,residual_rate_q1000=500,seam_steps=0,seam_rate_q1000=500,seam_strength_q1000=0)
    u=dict(learn=1,cap_per_chart=128,max_add_per_chart_frame=128,consistency_radius_q1000=100,max_delta_q1000=100,admit_novel=1,replace_nearest=0)
    with tempfile.TemporaryDirectory() as tmp:
        for route in ((a.route,) if a.route else ('run','interpret')):
            d=pathlib.Path(tmp)/route;d.mkdir();(d/'mesh.json').write_text(json.dumps(job))
            q=run(exe,route,'creator_mesh_transfer.nex',d,0);assert q.returncode==0,q.stderr
            assert float(q.stdout)<1e-9
            raw=(d/'mesh-transfer.json').read_bytes();j=json.loads(raw)
            truth=b''.join(read(d/f'mesh_{f:03}.png',w,h) for f in range(t))
            bank={}
            for i in range(area):
                if not j['ids'][i]:continue
                vals=[inverse(j['curves'][9*i+3*c:9*i+3*c+3],truth[3*i+c],j['exposure']) for c in range(3)]
                if all(ok for _,ok in vals):bank.setdefault((j['ids'][i],j['faces'][i]),[]).append(i+1)
            assert bank and len(bank)<=8 and all(len(v)<=128 for v in bank.values())
            keys=sorted(bank);sources=[v for k in keys for v in bank[k]]
            seed=dict(schema='nex-material-chart-map/1',before_frame=1,horizon=1,charts=[[*k,0] for k in keys],sample_sources=sources)
            observed=[int(i<area and i+1 in sources or area<=i<2*area and (j['ids'][i],j['faces'][i]) in bank and i%2==0) for i in range(n)]
            eligible=[int(i>=area and j['ids'][i]>0 and not observed[i]) for i in range(n)]
            candidate=bytes(80+10*(i%3) if eligible[i//3] else v for i,v in enumerate(truth))
            for name,data in (('patch-chart-map.json',seed),('causal-chart-policy.json',p),('online-chart-policy.json',u)):
                (d/name).write_text(json.dumps(data))
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,candidate[3*lo:3*hi])
                write(d/f'observed_{f:03}.png',w,h,gray([255*v for v in observed[lo:hi]]))
                write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in eligible[lo:hi]]))
            # Remove original renderer RGB and material definitions; write truth only AFTER both methods.
            for path in d.glob('mesh*.png'):path.unlink()
            (d/'mesh.json').unlink()
            q=run(exe,route,'creator_material_causal_chart.nex',d,0);assert q.returncode==0,q.stderr
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            assert not list(d.glob('truth_*.png'))
            out,samples,models,report=solve(j,list(candidate),observed,eligible,seed,p,u)
            assert json.loads((d/META[0]).read_bytes())==samples and json.loads((d/META[2]).read_bytes())==report
            frozen,_,_,_=solve(j,list(candidate),observed,eligible,seed,p,dict(u,learn=0))
            actual=[];base=[];names=[]
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                for k,prefix in enumerate(PREFIXES):
                    name=f'{prefix}{f:03}.png';names.append(name);pixels=read(d/name,w,h)
                    if k==0:
                        actual.extend(pixels);assert all(abs(x-y)<=1 for x,y in zip(pixels,out[0][3*lo:3*hi]))
                    else:assert pixels==depth(out[k][lo:hi])
                name=f'chart-frame_{f:03}.png';names.append(name);pixels=read(d/name,w,h);base.extend(pixels)
                assert all(abs(x-y)<=1 for x,y in zip(pixels,frozen[0][3*lo:3*hi]))
                name=f'chart-reason_{f:03}.png';names.append(name);assert read(d/name,w,h)==depth(frozen[1][lo:hi])
                write(d/f'truth_{f:03}.png',w,h,truth[3*lo:3*hi])
            assert actual[3*area:6*area]==base[3*area:6*area]  # frame 1 cannot use its own observations
            assert all(src in report['frame_sources'][i//area] and (src-1)//area<i//area for i,src in enumerate(out[4]) if src)
            assert sum(eligible)>0 and any(v==6 for v in out[1])
            expected=compare(list(candidate),base,actual,list(truth),eligible,frozen[1],out[1],area,t)
            q=run(exe,route,'creator_material_online_eval.nex',d,-1);assert q.returncode==0 and not (d/'online-chart-eval.json').exists(),q.stderr
            q=run(exe,route,'creator_material_online_eval.nex',d,0);assert q.returncode==0,q.stderr
            ev=(d/'online-chart-eval.json').read_bytes();assert json.loads(ev)==dict(schema='nex-material-online-eval/1',frames=t,metrics=expected)
            assert expected[0]==sum(eligible)==sum(expected[4*k] for k in range(1,5))
            # A claimed abstention that modifies candidate RGB must be rejected.
            index=next(i for i,v in enumerate(out[1]) if v!=6);f=index//area;pix=index%area
            path=d/f'online-frame_{f:03}.png';old=path.read_bytes();bad=list(read(path,w,h));bad[3*pix]=(bad[3*pix]+1)%256;write(path,w,h,bad)
            q=run(exe,route,'creator_material_online_eval.nex',d,0);assert q.returncode!=0 and (d/'online-chart-eval.json').read_bytes()==ev
            path.write_bytes(old)
            print(route,'seed',len(sources),'refits',report['refits'],'final memory',len(report['final_sources']),
                  'all/common/gained/lost/neither [count, candidate SSE, frozen SSE, online SSE]',
                  [expected[k:k+4] for k in range(0,20,4)],flush=True)
            routes.append((raw,tuple((d/name).read_bytes() for name in names+list(META)),ev))
        if not a.route:assert routes[0]==routes[1]
    print('PASS actual online mesh: causal prefix, matched domains, abstention integrity, independent RGB and exact route parity')
if __name__=='__main__':main()
