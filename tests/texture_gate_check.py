"""Gradient, exact target-free deployment and checkpoint admission."""
import argparse,json,math,pathlib,tempfile,hashlib
from film_test_io import run,read,write,gray,depth,clear
from texture_gate_oracle import probs,mixture,apply
from texture_memory_check import fixture

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    rows=[([(i+2*j)%7/6 for j in range(9)],[(3*i+j)%11/10 for j in range(9)],[(2*i+3*j)%9/8 for j in range(3)]) for i in range(5)]
    w=[(i%9-4)/7 for i in range(27)]
    def loss(w):return math.fsum((v-t)**2 for x,c,y in rows for v,t in zip(mixture(probs(w,x),c),y))/15
    ck=dict(schema='nex-texture-gate/1',updates=1,weights=w,constant=[.2,.3,.5]);routes=[];err=0.;total=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);j,base,obs,elig=fixture();w0,h,t=j['width'],j['height'],j['frames'];area=w0*h;names=[f'{p}_{f:03}.png' for f in range(t) for p in ('frame','mixture','mean-source','guided-source')];(d/'mesh-transfer.json').write_text(json.dumps(j));path=d/'texture-gate.json'
        def inputs(data):
            for f in range(t):
                a,b=f*area,(f+1)*area;write(d/f'candidate_{f:03}.png',w0,h,data[3*a:3*b]);write(d/f'observed_{f:03}.png',w0,h,gray([255*v for v in obs[a:b]]));write(d/f'eligible_{f:03}.png',w0,h,gray([255*v for v in elig[a:b]]))
        for b in ('run','interpret'):
            p=run(exe,b,'creator_texture_gate_gradient.nex',d);assert p.returncode==0,p.stderr;v=list(map(float,p.stdout.splitlines()));assert len(v)==32 and abs(v[0]-loss(w))<1e-12
            for i in range(27):
                x=w.copy();y=w.copy();x[i]+=1e-6;y[i]-=1e-6;err=max(err,abs((loss(x)-loss(y))/2e-6-v[1+i]))
            assert err<1e-8;assert abs(sum(v[28:31])-1)<1e-12 and all(0<=x<=1 for x in v[28:31]);assert abs(v[-1]-math.fsum((v0-y0)**2 for _,c,y in rows for v0,y0 in zip(mixture(v[28:31],c),y))/15)<1e-12
            # Fitted mixture must beat every convex mixture on a coarse simplex grid.
            assert all(v[-1]<=math.fsum((v0-y0)**2 for _,c,y in rows for v0,y0 in zip(mixture([i/20,k/20,1-(i+k)/20],c),y))/15+1e-12 for i in range(21) for k in range(21-i))
            inputs(base);path.write_text(json.dumps(ck));files=[]
            for method in (0,1):
                clear(d,names);p=run(exe,b,'creator_texture_gate.nex',d,-1,method);assert p.returncode==0 and not any((d/n).exists() for n in names),p.stderr
                p=run(exe,b,'creator_texture_gate.nex',d,0,method);assert p.returncode==0,p.stderr;want=apply(j,base,obs,elig,ck,method)
                for f in range(t):
                    a,z=f*area,(f+1)*area
                    for prefix,data in [('frame',want[0][3*a:3*z]),('mixture',want[1][3*a:3*z]),('mean-source',depth(want[2][a:z])),('guided-source',depth(want[3][a:z]))]:assert read(d/f'{prefix}_{f:03}.png',w0,h)==data,(b,method,prefix,f);total+=len(data)
                files.append([(d/n).read_bytes() for n in names]);assert all(want[0][3*i:3*i+3]==base[3*i:3*i+3] for i in range(len(obs)) if not elig[i] or not want[2][i]);clear(d,names)
            p=run(exe,b,'creator_texture_gate.nex',d,3,1);assert p.returncode==0,p.stderr;assert all((d/n).read_bytes()==v for n,v in zip(names,files[1]) if n.endswith('_002.png'));clear(d,names)
            inputs(bytes(255-v if i//(3*area)==3 else v for i,v in enumerate(base)));p=run(exe,b,'creator_texture_gate.nex',d,0,1);assert p.returncode==0,p.stderr;assert all((d/n).read_bytes()==v for n,v in zip(names,files[1]) if not n.endswith('_003.png'));clear(d,names);inputs(base)
            for bad in (dict(ck,weights=[]),dict(ck,constant=[1,1,0]),dict(ck,updates=0)):
                path.write_text(json.dumps(bad));p=run(exe,b,'creator_texture_gate.nex',d,0,1);assert p.returncode!=0 and not any((d/n).exists() for n in names)
            routes.append(files)
        assert routes[0]==routes[1]
    print(f'PASS mixture: 54 finite differences max {err:.17g}, {total} independent channels, 32 exact PNG pairs, 6 checkpoint refusals, causal preview')
if __name__=='__main__':main()
