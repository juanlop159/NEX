"""Real mesh renderer -> historical capture -> causal material field -> held frame."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from mesh_transfer_check import inverse
from material_causal_chart_oracle import train,oracle
from material_causal_chart_check import PREFIXES,META,TOOL
ROOT=pathlib.Path(__file__).resolve().parents[1]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True)
    job=json.loads((ROOT/'examples/creator/mesh-transfer.json').read_text())
    job.update(width=12,height=12,frames=4)
    job['materials'][0]=job['materials'][0][:5]
    w,h,t=12,12,4;area=w*h;n=area*t;before=3;routes=[]
    policy=dict(end_frame=4,radius_q1000=2000,min_neighbors=1,min_mass_q1000=1,min_count=1,blend_q1000=1000,max_variance_q1000000=1000000,fallback=1,coarse=2,levels=2,residual_steps=4,residual_rate_q1000=500,seam_steps=0,seam_rate_q1000=500,seam_strength_q1000=0)
    with tempfile.TemporaryDirectory() as tmp:
        for route in ((a.route,) if a.route else ('run','interpret')):
            d=pathlib.Path(tmp)/route;d.mkdir();(d/'mesh.json').write_text(json.dumps(job))
            q=run(exe,route,'creator_mesh_transfer.nex',d,0);assert q.returncode==0,q.stderr
            assert float(q.stdout)<1e-9
            raw=(d/'mesh-transfer.json').read_bytes();j=json.loads(raw)
            truth=b''.join(read(d/f'mesh_{f:03}.png',w,h) for f in range(t))
            bank={}
            for i in range(before*area):
                if not j['ids'][i]:continue
                vals=[inverse(j['curves'][9*i+3*c:9*i+3*c+3],truth[3*i+c],j['exposure']) for c in range(3)]
                if all(ok for _,ok in vals):bank.setdefault((j['ids'][i],j['faces'][i]),[]).append(i+1)
            assert bank and len(bank)<=8
            keys=sorted(bank);sources=[v for k in keys for v in bank[k]]
            m=dict(schema='nex-material-chart-map/1',before_frame=before,horizon=before,charts=[[*k,0] for k in keys],sample_sources=sources)
            observed=[int(i<before*area and j['ids'][i]>0) for i in range(n)]
            eligible=[int(i>=before*area and j['ids'][i]>0) for i in range(n)]
            candidate=bytes(80+10*(i%3) if eligible[i//3] else v for i,v in enumerate(truth))
            (d/'patch-chart-map.json').write_text(json.dumps(m));(d/'causal-chart-policy.json').write_text(json.dumps(policy))
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,candidate[3*lo:3*hi])
                write(d/f'observed_{f:03}.png',w,h,gray([255*v for v in observed[lo:hi]]))
                write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in eligible[lo:hi]]))
            # No target RGB or original mesh materials are present during reconstruction.
            for name in d.glob('mesh*.png'):name.unlink()
            (d/'mesh.json').unlink()
            samples,models,same,mixed=train(j,candidate,m,policy,None)
            want=oracle(j,list(candidate),eligible,m,policy,models)
            q=run(exe,route,TOOL,d,0);assert q.returncode==0,q.stderr
            assert json.loads((d/META[0]).read_bytes())==samples
            report=json.loads((d/META[2]).read_bytes());assert report['reason_counts']==want[6]
            recovered=[i for i in range(n) if want[1][i]==6]
            assert recovered and sum(eligible)>0
            names=[];output=[]
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                name=f'chart-frame_{f:03}.png';pixels=read(d/name,w,h);output.extend(pixels);names.append(name)
                assert all(abs(x-y)<=1 for x,y in zip(pixels,want[0][3*lo:3*hi]))
                for k,prefix in enumerate(PREFIXES[1:],1):
                    name=f'{prefix}{f:03}.png';assert read(d/name,w,h)==depth(want[k][lo:hi]);names.append(name)
            for i in range(n):
                if want[1][i]!=6:assert output[3*i:3*i+3]==list(candidate[3*i:3*i+3])
                else:
                    at=want[4][i]-1;assert at+1 in sources and observed[at] and at//area<before
                    assert (j['ids'][at],j['faces'][at])==(j['ids'][i],j['faces'][i])
            def sse(data,indices):
                return sum((data[3*i+c]-truth[3*i+c])**2 for i in indices for c in range(3))
            selected=[i for i,v in enumerate(eligible) if v]
            print(route,'charts',len(keys),'historical',len(sources),'supported',len(recovered),'eligible',len(selected),
                  'paired SSE',sse(candidate,recovered),sse(output,recovered),'all eligible SSE',sse(candidate,selected),sse(output,selected),flush=True)
            routes.append((raw,tuple((d/k).read_bytes() for k in names+list(META))))
        if not a.route:assert routes[0]==routes[1]
    print('PASS actual mesh chart bridge: hidden target, paired support, six diagnostic passes and cross-route files')
if __name__=='__main__':main()
