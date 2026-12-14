"""Exact RGB/provenance, old baseline equivalence, causality, and malformed inputs."""
import argparse,json,pathlib,tempfile,hashlib
from film_test_io import run,read,write,gray,depth,clear
from mesh_transfer_check import display
from mesh_transfer_bridge_check import restore as parent_restore
from texture_memory_oracle import restore

def fixture():
    w,h,t=4,2,4;ids=[];faces=[];chart=[];curves=[];base=[];obs=[];elig=[]
    for f in range(t):
        for y in range(h):
            for x in range(w):
                ids.append(2 if x==3 else 1);faces.append(1+y);chart.extend([-.72+.44*x+.03*f,-.4+.8*y,0]);obs.append(int(f<2));elig.append(int(f>=2))
                for c in range(3):
                    k=[.02+.01*c,.55+.17*f+.08*c,.08];curves.extend(k);a=(.15 if x%2 else .8)+.01*c
                    base.append(display(k[0]+a*(k[1]+a*k[2]),1) if f<2 else display(k[0]+(a+.05)*(k[1]+(a+.05)*k[2]),1))
    base[0]=255; base[-1]=255
    return dict(schema='nex-mesh-transfer/1',width=w,height=h,frames=t,exposure=1,ids=ids,faces=faces,chart=chart,curves=curves),bytes(base),obs,elig

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=11);ap.add_argument('--tail-only',action='store_true');a=ap.parse_args()
    if a.tail_only:a.start,a.stop=5,6
    exe=a.nex.resolve(strict=True)
    j,base,obs,elig=fixture();w,h,t=j['width'],j['height'],j['frames'];area=w*h
    policy=dict(radius_q1000=750,horizon=3,blend_q1000=1000,method=5,threshold_q1000=180)
    cases=[dict(policy,method=m) for m in range(6)]+[dict(policy,blend_q1000=500),dict(policy,blend_q1000=0),dict(policy,horizon=1),dict(policy,radius_q1000=10),dict(policy,threshold_q1000=1)]
    assert 0<=a.start<a.stop<=len(cases); full_cases=cases; cases=cases[a.start:a.stop]
    prefixes=('frame','source','support','variance','radius','method');names=[f'{p}_{f:03}.png' for f in range(t) for p in prefixes]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);desc=d/'mesh-transfer.json';desc.write_text(json.dumps(j));routes=[];total=0
        def inputs(data,observed=obs,eligible=elig):
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,data[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*v for v in observed[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in eligible[a:b]]))
        def invoke(b,m,p):
            (d/'texture-policy.json').write_text(json.dumps(p));return run(exe,b,'creator_texture_memory.nex',d,m)
        for b in ((a.route,) if a.route else ('run','interpret')):
            inputs(base);files=[]
            for case in cases:
                clear(d,names);want=restore(j,base,obs,elig,case)
                if case['method']==1:assert want[:3]==parent_restore(j,base,obs,elig,case)
                p=invoke(b,-1,case);assert p.returncode==0 and not any((d/k).exists() for k in names),p.stderr
                p=invoke(b,0,case);assert p.returncode==0,p.stderr;assert json.loads(p.stdout)==dict(schema='nex-texture-memory/1',selected=sum(elig),recovered=sum(x>0 for x in want[1]))
                for f in range(t):
                    start,z=f*area,(f+1)*area
                    expected=[want[0][3*start:3*z]]+[depth(v[start:z]) for v in want[1:]]
                    for prefix,data in zip(prefixes,expected):
                        got=read(d/f'{prefix}_{f:03}.png',w,h);assert got==data,(b,case,prefix,f,got,data);total+=len(data)
                for i,s in enumerate(want[1]):
                    if s:assert (s-1)//area<i//area and obs[s-1] and (j['ids'][s-1],j['faces'][s-1])==(j['ids'][i],j['faces'][i])
                    else:assert want[0][3*i:3*i+3]==base[3*i:3*i+3]
                files.append([(d/k).read_bytes() for k in names])
            routes.append(files);print("case hashes",[(a.start+i,hashlib.sha256(b"".join(v)).hexdigest()) for i,v in enumerate(files)],flush=True)
            if not a.tail_only and (a.start!=0 or a.stop!=len(full_cases)):continue
            ref=files[5-a.start]
            clear(d,names);p=invoke(b,3,policy);assert p.returncode==0,p.stderr
            assert {k for k in names if (d/k).exists()}=={k for k in names if k.endswith('_002.png')}
            assert all((d/k).read_bytes()==ref[i] for i,k in enumerate(names) if k.endswith('_002.png'));clear(d,names)
            # Changing a future frame (including its observation status) cannot alter earlier outputs.
            changed=bytes(255-x if i//(3*area)==3 else x for i,x in enumerate(base));newobs=obs[:3*area]+[1]*area;newelig=elig[:3*area]+[0]*area;inputs(changed,newobs,newelig)
            p=invoke(b,0,policy);assert p.returncode==0,p.stderr;assert all((d/k).read_bytes()==ref[i] for i,k in enumerate(names) if not k.endswith('_003.png'));clear(d,names);inputs(base)
            for bad in (dict(policy,method=6),dict(policy,threshold_q1000=0),dict(policy,blend_q1000=1001),dict(policy,horizon=0),dict(policy,radius_q1000=0)):
                p=invoke(b,0,bad);assert p.returncode!=0 and not any((d/k).exists() for k in names)
            write(d/'eligible_000.png',w,h,gray([255]*area));p=invoke(b,0,policy);assert p.returncode!=0 and not any((d/k).exists() for k in names)
        if not a.route:assert routes[0]==routes[1]
        digest=hashlib.sha256(b"".join(x for case in routes[0] for x in case)).hexdigest();print("PNG bundle SHA256",digest)
    print(f'PASS texture memory: {total} independent channel comparisons, {len(cases)*len(names)} PNGs per route, {6*len(routes) if a.tail_only or (a.start==0 and a.stop==len(full_cases)) else 0} refusals, preview and causality checked in full suite')
if __name__=='__main__':main()
