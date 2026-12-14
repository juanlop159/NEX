"""Independent field reconstruction including chronological model selection and exact abstention."""
import argparse,json,pathlib,tempfile,hashlib
from film_test_io import run,read,write,gray,depth,clear
from texture_field_oracle import restore
from mesh_transfer_check import display,evalc

def fixture():
    w=h=4;t=4;ids=[];faces=[];chart=[];curves=[];rgb=[];obs=[];eligible=[]
    for f in range(t):
        for y in range(h):
            for x in range(w):
                u=-.65+.4*x+.027*f;v=-.66+.4*y-.018*f;chart.extend([u,v,0]);ids.append(1);faces.append(1 if x<3 else 2);obs.append(int(f<2));eligible.append(int(f>=2))
                for c in range(3):
                    k=[.04,.5+.1*f+.05*c,.03];curves.extend(k);a=.45+.16*u-.12*v+.03*c;rgb.append(display(evalc(k,a),1) if f<2 else 95+10*c)
    rgb[0]=255
    return dict(schema='nex-mesh-transfer/1',width=w,height=h,frames=t,exposure=1,ids=ids,faces=faces,chart=chart,curves=curves),bytes(rgb),obs,eligible

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));ap.add_argument('--start',type=int,default=0);ap.add_argument('--stop',type=int,default=7);ap.add_argument('--tail-only',action='store_true');args=ap.parse_args();
    if args.tail_only:args.start,args.stop=0,1
    assert 0<=args.start<args.stop<=7
    exe=args.nex.resolve(strict=True)
    j,base,obs,eligible=fixture();w,h,t=j['width'],j['height'],j['frames'];area=w*h;names=[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','source','support')];policy=dict(radius_q1000=700,horizon=3,blend_q1000=1000,basis=0,ridge_q1000000=1000)
    cases=[dict(policy,basis=m) for m in range(4)]+[dict(policy,blend_q1000=500),dict(policy,blend_q1000=0),dict(policy,horizon=1)]
    cases=cases[args.start:args.stop]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'mesh-transfer.json').write_text(json.dumps(j));pol=d/'field-policy.json';routes=[];total=0
        def inputs(rgb):
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w,h,rgb[3*a:3*b]);write(d/f'observed_{f:03}.png',w,h,gray([255*v for v in obs[a:b]]));write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in eligible[a:b]]))
        def invoke(b,m,p):pol.write_text(json.dumps(p));return run(exe,b,'creator_texture_field.nex',d,m)
        for b in ((args.route,) if args.route else ('run','interpret')):
            inputs(base);files=[]
            for p in cases:
                clear(d,names);want=restore(j,base,obs,eligible,p);r=invoke(b,-1,p);assert r.returncode==0 and not any((d/k).exists() for k in names),r.stderr
                r=invoke(b,0,p);assert r.returncode==0,r.stderr;assert json.loads(r.stdout)==dict(schema='nex-texture-field/1',selected=sum(eligible),recovered=sum(v>0 for v in want[1]),fits=want[3])
                for f in range(t):
                    a,z=f*area,(f+1)*area
                    for prefix,data in [('frame',want[0][3*a:3*z]),('source',depth(want[1][a:z])),('support',depth(want[2][a:z]))]:
                        got=read(d/f'{prefix}_{f:03}.png',w,h);assert got==data,(b,p,prefix,f,got,data);total+=len(got)
                files.append([(d/k).read_bytes() for k in names]);assert all(want[0][3*i:3*i+3]==base[3*i:3*i+3] for i in range(len(obs)) if not want[1][i])
            routes.append(files);print(b,"case hashes",[(args.start+i,hashlib.sha256(b"".join(v)).hexdigest()) for i,v in enumerate(files)],flush=True)
            if not args.tail_only and (args.start!=0 or args.stop!=7):continue
            clear(d,names);r=invoke(b,3,policy);assert r.returncode==0,r.stderr;assert all((d/k).read_bytes()==v for k,v in zip(names,files[0]) if k.endswith('_002.png'));assert sum((d/k).exists() for k in names)==3
            clear(d,names);inputs(bytes(255-x if i//(3*area)==3 else x for i,x in enumerate(base)));r=invoke(b,0,policy);assert r.returncode==0,r.stderr;assert all((d/k).read_bytes()==v for k,v in zip(names,files[0]) if not k.endswith('_003.png'));inputs(base);clear(d,names)
            for bad in (dict(policy,basis=4),dict(policy,ridge_q1000000=0),dict(policy,radius_q1000=0),dict(policy,blend_q1000=1001)):
                r=invoke(b,0,bad);assert r.returncode!=0 and not any((d/k).exists() for k in names)
        if not args.route:assert routes[0]==routes[1]
    print(f'PASS texture field: {total} independent channel values, {len(cases)*len(names)} PNGs per route, 4 refusals per full/tail route; partial cases compare independently')
if __name__=='__main__':main()
