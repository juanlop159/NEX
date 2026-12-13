"""Actual renderer calibration, albedo-free descriptor and causal restoration oracle."""
import argparse,copy,json,math,pathlib,tempfile
from film_test_io import run,read,write,gray,depth,clear
from mesh_transfer_check import display,inverse,evalc
ROOT=pathlib.Path(__file__).resolve().parents[1]
def restore(j,base,obs,elig,policy):
    w,h,t=j['width'],j['height'],j['frames'];area=w*h;n=area*t;e=j['exposure'];ids=j['ids'];faces=j['faces'];chart=j['chart'];curves=j['curves'];r2=(policy['radius_q1000']/1000)**2;blend=policy['blend_q1000']/1000
    out=bytearray(base);src=[0]*n;support=[0]*n;bank={}
    for i in range(n):
        if obs[i] and ids[i]:
            a=[inverse(curves[9*i+3*c:9*i+3*c+3],base[3*i+c],e) for c in range(3)]
            if all(v[1] for v in a):bank[i]=[v[0] for v in a]
    for i in range(n):
        if not(elig[i] and ids[i] and blend):continue
        f=i//area;rows=[]
        for k,col in bank.items():
            old=k//area
            if old>=f or f-old>policy['horizon'] or (ids[k],faces[k])!=(ids[i],faces[i]):continue
            dist=sum((chart[3*i+c]-chart[3*k+c])**2 for c in range(3))
            if dist<r2:rows.append((k,col,dist,(1-dist/r2)/(f-old)))
        if not rows or (blend<1 and 255 in base[3*i:3*i+3]):continue
        src[i]=min(rows,key=lambda r:(r[2],-r[0]))[0]+1;support[i]=len(rows);den=math.fsum(r[3] for r in rows)
        for c in range(3):
            a=math.fsum(r[1][c]*r[3] for r in rows)/den;v=evalc(curves[9*i+3*c:9*i+3*c+3],a)
            if blend<1:
                q=(base[3*i+c]/255)**2;old=q/((1-q)*e);v=old+blend*(v-old)
            out[3*i+c]=display(v,e)
    return bytes(out),src,support

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));args=ap.parse_args();exe=args.nex.resolve(strict=True)
    job=json.loads((ROOT/'examples/creator/mesh-transfer.json').read_text());policy=json.loads((ROOT/'examples/creator/transfer-policy.json').read_text());w=h=8;area=64;t=3;n=192;routes=[];total=0
    with tempfile.TemporaryDirectory() as tmp:
        for backend in ((args.route,) if args.route else ('run','interpret')):
            d=pathlib.Path(tmp)/backend;d.mkdir();mesh=d/'mesh.json';mesh.write_text(json.dumps(job));desc=d/'mesh-transfer.json';pol=d/'transfer-policy.json';pol.write_text(json.dumps(policy))
            p=run(exe,backend,'creator_mesh_transfer.nex',d,-1);assert p.returncode==0 and not desc.exists() and not list(d.glob('*.png')),p.stderr
            p=run(exe,backend,'creator_mesh_transfer.nex',d,0);assert p.returncode==0,p.stderr;error=float(p.stdout);assert error<1e-12
            raw=desc.read_bytes();j=json.loads(raw);assert len(j['ids'])==n and len(j['curves'])==9*n and {0,1,2}==set(j['ids'])
            names=[f'{p}_{f:03}.png' for f in range(t) for p in ('mesh','mesh-id','mesh-face')];original=[(d/k).read_bytes() for k in names]
            truth=b''.join(read(d/f'mesh_{f:03}.png',w,h) for f in range(t))
            p=run(exe,backend,'creator_mesh.nex',d,0);assert p.returncode==0,p.stderr
            for f in range(t):
                assert (d/f'frame_{f:03}.png').read_bytes()==(d/f'mesh_{f:03}.png').read_bytes()
                assert read(d/f'id_{f:03}.png',w,h)[::3]==bytes(j['ids'][f*area:(f+1)*area])
            changed=copy.deepcopy(job);changed['materials'][0][:3]=[40,900,20];changed['materials'][0][7:10]=[950,60,80];changed['materials'][1][:3]=[900,50,80];mesh.write_text(json.dumps(changed))
            p=run(exe,backend,'creator_mesh_transfer.nex',d,0);assert p.returncode==0,p.stderr
            assert desc.read_bytes()==raw and any((d/k).read_bytes()!=v for k,v in zip(names,original) if k.startswith('mesh_'))
            mesh.write_text(json.dumps(job));desc.write_bytes(raw)
            obs=[int(i<2*area and j['ids'][i]>0) for i in range(n)];elig=[int(i>=2*area and j['ids'][i]>0) for i in range(n)]
            candidate=bytes((90+10*(i%3)) if elig[i//3] else v for i,v in enumerate(truth));outnames=[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','source','support')]
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,candidate[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in obs[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in elig[a:b]]))
            for k in names:(d/k).unlink()
            clear(d,outnames);p=run(exe,backend,'creator_mesh_transfer_restore.nex',d,-1);assert p.returncode==0 and not any((d/k).exists() for k in outnames),p.stderr
            want,src,support=restore(j,candidate,obs,elig,policy);p=run(exe,backend,'creator_mesh_transfer_restore.nex',d,0);assert p.returncode==0,p.stderr
            meta=json.loads(p.stdout);assert meta['selected']==sum(elig) and meta['recovered']==sum(x>0 for x in src)>0
            for f in range(t):
                a,b=f*area,(f+1)*area
                for prefix,v in [('frame',want[3*a:3*b]),('source',depth(src[a:b])),('support',depth(support[a:b]))]:assert read(d/f'{prefix}_{f:03}.png',w,h)==v;total+=len(v)
            for i,s in enumerate(src):
                if s:assert (s-1)//area<i//area and obs[s-1] and (j['ids'][s-1],j['faces'][s-1])==(j['ids'][i],j['faces'][i])
                if not s:assert want[3*i:3*i+3]==candidate[3*i:3*i+3]
            files=[(d/k).read_bytes() for k in outnames];clear(d,outnames)
            p=run(exe,backend,'creator_mesh_transfer_restore.nex',d,3);assert p.returncode==0,p.stderr
            assert all((d/k).read_bytes()==v for k,v in zip(outnames,files) if k.endswith('_002.png')) and sum((d/k).exists() for k in outnames)==3;clear(d,outnames)
            for bad in (dict(policy,radius_q1000=0),dict(policy,blend_q1000=1001)):
                pol.write_text(json.dumps(bad));p=run(exe,backend,'creator_mesh_transfer_restore.nex',d,0);assert p.returncode!=0 and not any((d/k).exists() for k in outnames)
            pol.write_text(json.dumps(policy));write(d/'eligible_000.png',w,h,gray([255]*area));p=run(exe,backend,'creator_mesh_transfer_restore.nex',d,0);assert p.returncode!=0 and not any((d/k).exists() for k in outnames)
            routes.append((raw,original,files,meta));sse=lambda rgb:sum((a-b)**2 for i,(a,b) in enumerate(zip(rgb,truth)) if elig[i//3]);print(backend,meta,'HDR residual',error,'selected RGB8 SSE',sse(candidate),'->',sse(want),flush=True)
        if not args.route:assert routes[0]==routes[1]
    print(f'PASS actual mesh bridge: {total} exact channel values, descriptor independent of albedo, renderer and reconstruction oracles, per-route 3 refusals')
if __name__=='__main__':main()
