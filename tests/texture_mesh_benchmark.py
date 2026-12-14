"""Renderer-derived held texture benchmark. No target files available during restoration."""
import argparse, json, math, pathlib, tempfile
from film_test_io import run,read,write,gray,depth,clear
from texture_memory_oracle import restore
ROOT=pathlib.Path(__file__).resolve().parents[1]

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--family',type=int,choices=(1,2,5));args=ap.parse_args();exe=args.nex.resolve(strict=True)
    for family in ((args.family,) if args.family else (1,2,5)):
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp);job=json.loads((ROOT/'examples/creator/mesh-transfer.json').read_text());job.update(width=16,height=16,frames=4);job['materials'][0][5]=family;job['materials'][0][6]=350
            (d/'mesh.json').write_text(json.dumps(job));p=run(exe,'run','creator_mesh_transfer.nex',d,0);assert p.returncode==0,p.stderr;assert float(p.stdout)<1e-12
            j=json.loads((d/'mesh-transfer.json').read_text());w=h=16;t=4;area=w*h;n=area*t
            truth=b''.join(read(d/f'mesh_{f:03}.png',w,h) for f in range(t));obs=[int(i<2*area and j['ids'][i]>0) for i in range(n)];elig=[int(i>=2*area and j['ids'][i]>0) for i in range(n)]
            candidate=bytes(math.floor(max(0,min(255,v+(18 if elig[i//3] else 2 if obs[i//3] else 0)*math.sin(7*i+family)))+.5) for i,v in enumerate(truth))
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,candidate[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in obs[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in elig[a:b]]))
            for p in d.glob('mesh*.png'):p.unlink()
            names=[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','source','support','variance','radius','method')];results=[]
            for mode,blend in [(0,0),(1,500),(2,500),(3,500),(4,500),(5,500),(1,1000),(2,1000),(3,1000),(4,1000),(5,1000)]:
                policy=dict(radius_q1000=450,horizon=4,blend_q1000=blend,method=mode,threshold_q1000=180);(d/'texture-policy.json').write_text(json.dumps(policy));clear(d,names)
                p=run(exe,'run','creator_texture_memory.nex',d,0);assert p.returncode==0,p.stderr
                want=restore(j,candidate,obs,elig,policy);assert json.loads(p.stdout)['recovered']==sum(x>0 for x in want[1]);assert all(want[0][3*i:3*i+3]==candidate[3*i:3*i+3] for i in range(n) if not elig[i]);
                for f in range(t):
                    a,b=f*area,(f+1)*area;expected=[want[0][3*a:3*b]]+[depth(v[a:b]) for v in want[1:]]
                    for prefix,data in zip(('frame','source','support','variance','radius','method'),expected):assert read(d/f'{prefix}_{f:03}.png',w,h)==data,(family,mode,blend,prefix,f)
                error=sum((a-b)**2 for i,(a,b) in enumerate(zip(want[0],truth)) if elig[i//3]);results.append([mode,blend,sum(x>0 for x in want[1]),error])
            print('family',family,'selected',sum(elig),'results',results,flush=True)
    print('PASS real mesh texture comparison; fixed policies, independent outputs and protected pixels',flush=True)
if __name__=='__main__':main()
