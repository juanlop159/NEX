"""Train on analytic fixtures only; compare learned/constant gate on procedural meshes."""
import argparse,json,math,pathlib,tempfile
from film_test_io import run,read,write,gray
from texture_gate_oracle import apply
ROOT=pathlib.Path(__file__).resolve().parents[1]
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--updates',type=int,default=128);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    totals=[0,0,0]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);p=run(exe,'run','creator_texture_gate_train.nex',d,0,args.updates);assert p.returncode==0,p.stderr;ck=json.loads((d/'texture-gate.json').read_text())
        for family in (1,2,5):
            job=json.loads((ROOT/'examples/creator/mesh-transfer.json').read_text());job.update(width=16,height=16,frames=4);job['materials'][0][5]=family;job['materials'][0][6]=350
            (d/'mesh.json').write_text(json.dumps(job));p=run(exe,'run','creator_mesh_transfer.nex',d,0);assert p.returncode==0,p.stderr;assert float(p.stdout)<1e-12
            j=json.loads((d/'mesh-transfer.json').read_text());w=h=16;t=4;area=w*h;n=area*t
            truth=b''.join(read(d/f'mesh_{f:03}.png',w,h) for f in range(t));obs=[int(i<2*area and j['ids'][i]>0) for i in range(n)];elig=[int(i>=2*area and j['ids'][i]>0) for i in range(n)]
            candidate=bytes(math.floor(max(0,min(255,v+(18 if elig[i//3] else 2 if obs[i//3] else 0)*math.sin(7*i+family)))+.5) for i,v in enumerate(truth))
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,candidate[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in obs[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in elig[a:b]]))
            for p in d.glob('mesh*.png'):p.unlink()
            sse=lambda rgb:sum((a-b)**2 for i,(a,b) in enumerate(zip(rgb,truth)) if elig[i//3]);results=[sse(candidate)]
            for mode in (0,1):
                p=run(exe,'run','creator_texture_gate.nex',d,0,mode);assert p.returncode==0,p.stderr;want=apply(j,candidate,obs,elig,ck,mode)
                got=b''.join(read(d/f'frame_{f:03}.png',w,h) for f in range(t));assert got==want[0];assert b''.join(read(d/f'mixture_{f:03}.png',w,h) for f in range(t))==want[1];results.append(sse(got))
            totals=[a+b for a,b in zip(totals,results)];print('family',family,'selected',sum(elig),'candidate/constant/learned SSE',results,flush=True)
    print('pooled SSE',totals,'PASS mesh gate output oracle (not superiority test)')
if __name__=='__main__':main()
