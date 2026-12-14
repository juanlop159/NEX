"""Compare the actual NEX optimizer to independent scalar training, both routes."""
import argparse,math,pathlib,tempfile
from film_test_io import run
from texture_gate_oracle import probs,mixture

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    rows=[([(i+2*j)%7/6 for j in range(9)],[(3*i+j)%11/10 for j in range(9)],[(2*i+3*j)%9/8 for j in range(3)]) for i in range(5)]
    w=[0.]*27
    for _ in range(8):
        g=[0.]*27
        for x,col,target in rows:
            p=probs(w,x);y=mixture(p,col)
            for k in range(3):
                d=2*math.fsum((y[c]-target[c])*(col[k*3+c]-y[c]) for c in range(3))
                for j in range(9):g[k*9+j]+=p[k]*d*x[j]
        w=[a-100*b/15 for a,b in zip(w,g)]
    expected=w+[math.fsum((v-t)**2 for x,c,y in rows for v,t in zip(mixture(probs(w,x),c),y))/15]
    with tempfile.TemporaryDirectory() as tmp:
        routes=[];err=0.
        for b in ('run','interpret'):
            p=run(exe,b,'creator_texture_gate_optimizer_probe.nex',pathlib.Path(tmp));assert p.returncode==0,p.stderr
            got=list(map(float,p.stdout.splitlines()));assert len(got)==28
            err=max(err,max(abs(a-b) for a,b in zip(got,expected)));assert err<1e-11;routes.append(p.stdout)
        assert routes[0]==routes[1]
    print(f'PASS optimizer: 56 values across routes, max difference {err:.17g}, exact eight-step parity')
if __name__=='__main__':main()
