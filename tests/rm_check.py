"""Independent RGB/source/age/fit reference and no future/recursive leakage."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read,write,gray,depth
from rm_oracle import restore

def fixture():
    w,h,t=4,3,4;ids=[];uv=[];rgb=[];obs=[];elig=[]
    for f in range(t):
        for y in range(h):
            for x in range(w):
                id=1 if f==0 else 2 if f==1 else 1 if x<3 else 2
                u=(-750+x*500)+(100 if f>=2 else 0);v=-750+750*y
                seen=f<2 or (f==2 and x==3) or (f==3 and y==0)
                ids.append(id);uv.extend([u,v]);obs.append(int(seen));elig.append(int(not seen))
                rgb.extend([round(110+id*30+u/20),round(100+v/20),round(160-id*30-u/30+v/30)] if seen else [40+f*5,60,90])
    return dict(frames=t,width=w,height=h,ids=ids,uv_q1000=uv,method=3,radius_q1000=800,horizon=3,blend_q1000=1000),bytes(rgb),obs,elig

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);args=ap.parse_args();exe=args.nex.resolve(strict=True)
    j,rgb,obs,elig=fixture();w,h,t=j['width'],j['height'],j['frames'];area=w*h
    names=[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','source','method','age')]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'surface-memory.json'
        def inputs(rgb,obs,elig):
            for f in range(t):
                a,b=f*area,(f+1)*area
                write(d/f'candidate_{f:03}.png',w,h,rgb[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*x for x in obs[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*x for x in elig[a:b]]))
        def clear():
            for n in names:(d/n).unlink(missing_ok=True)
        def invoke(b,mode,j):
            job.write_text(json.dumps(j));return run(exe,b,'creator_surface_memory.nex',d,mode)
        cases=[dict(j,method=m) for m in range(4)]+[dict(j,blend_q1000=0),dict(j,blend_q1000=500),dict(j,radius_q1000=0),dict(j,horizon=1)]
        routes=[];total=0
        for b in ('run','interpret'):
            inputs(rgb,obs,elig);files=[]
            for case in cases:
                clear();want,src,methods,ages=restore(case,rgb,obs,elig)
                p=invoke(b,-1,case);assert p.returncode==0 and not any((d/n).exists() for n in names),p.stderr
                meta=json.loads(p.stdout);assert meta==dict(schema='nex-surface-memory/1',selected=sum(elig),recovered=sum(s>0 for s in src),older=sum(a>1 for a in ages),fitted=sum(m==2 for m in methods))
                p=invoke(b,0,case);assert p.returncode==0,p.stderr
                for f in range(t):
                    a,z=f*area,(f+1)*area
                    for prefix,data in [('frame',want[3*a:3*z]),('source',depth(src[a:z])),('method',gray(methods[a:z])),('age',gray(ages[a:z]))]:
                        got=read(d/f'{prefix}_{f:03}.png',w,h);assert got==data,(b,case['method'],f,prefix,got,data);total+=len(data)
                for i,s in enumerate(src):
                    if s:assert (s-1)//area<i//area and obs[s-1] and j['ids'][s-1]==j['ids'][i]
                    if not elig[i]:assert want[3*i:3*i+3]==rgb[3*i:3*i+3]
                files.append([(d/n).read_bytes() for n in names]);clear()
            routes.append(files)
            p=invoke(b,3,j);assert p.returncode==0,p.stderr
            assert {n for n in names if (d/n).exists()}=={n for n in names if n.endswith('_002.png')}
            assert all((d/n).read_bytes()==files[3][i] for i,n in enumerate(names) if n.endswith('_002.png'));clear()
            # Alter all observations in frame 3. Every earlier output must remain exact.
            changed=bytes(255-v if i//(3*area)==3 else v for i,v in enumerate(rgb));inputs(changed,obs,elig)
            p=invoke(b,0,j);assert p.returncode==0,p.stderr
            assert all((d/n).read_bytes()==files[3][i] for i,n in enumerate(names) if not n.endswith('_003.png'));clear();inputs(rgb,obs,elig)
            for bad in (dict(j,method=4),dict(j,horizon=0),dict(j,radius_q1000=2001),dict(j,ids=j['ids'][:-1]),dict(j,uv_q1000=[1001]+j['uv_q1000'][1:])):
                p=invoke(b,0,bad);assert p.returncode!=0 and not any((d/n).exists() for n in names)
            write(d/'eligible_000.png',w,h,gray([255]*area));p=invoke(b,0,j);assert p.returncode!=0 and not any((d/n).exists() for n in names)
            inputs(rgb,obs,elig);write(d/'observed_000.png',w,h,gray([127]*area));p=invoke(b,0,j);assert p.returncode!=0 and not any((d/n).exists() for n in names)
        assert routes[0]==routes[1]
    print(f'PASS memory: {total} channel values, {len(cases)*len(names)} exact PNG pairs, no future leakage, exact preview, 14 refusals')
if __name__=='__main__':main()
