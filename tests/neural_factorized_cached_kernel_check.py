"""Exact cached/uncached stack parity for variable depth, heads and prompt widths."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_factorized_oracle import init,residual,rows
from neural_caption_adapter_oracle import unit
def near(a,b,eps=1e-9):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b)),(a,b)
def account(c,n,m,steps,method,gain):
    calls=steps*(1+method)
    if not gain:return [calls,0,0,0,0,0,0]
    values=2*c[6]*c[5]*m*c[4]
    return [calls,values,values*c[1]*calls,values*c[1],values*c[1]*(calls-1),5*c[6]*n*c[3],n*c[3]]
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'factorized-kernel.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            out=[]
            for c,n,per,m,t in (([4,3,2,2,2,1,1,3],4,2,3,.25),([4,5,2,3,2,2,2,4],6,3,4,.63),([4,768,2,2,2,2,2,3],4,2,3,.9)):
                di,e,z,h,head,heads,layers,ff=c;w=init(c,71);w[-h*z:]=[(i%5-2)/9 for i in range(h*z)]
                x=[(i%7-3)/5 for i in range(n*di)];ctx=[v for i in range(m) for v in unit([(j%11-5+i)/7 for j in range(e)])]
                settings=dict(schema='nex-factorized-kernel/1',config=c,tokens=n,per_frame=per,time=t,weights=w,x=x,context=ctx,dy=[0]*(n*z))
                job.write_text(json.dumps(settings));q=run(exe,route,'creator_factorized_cached_kernel.nex',d);assert q.returncode==0,q.stderr
                r=json.loads(q.stdout);assert r['schema']=='nex-factorized-cached-kernel/1'
                near(r['first'],residual(w,rows(x,di),rows(ctx,e),c,n,per,t))
                near(r['second'],residual(w,rows([v/2 for v in x],di),rows(ctx,e),c,n,per,1-t))
                assert r['account']==account(c,n,m,4,1,1)
                out.append(r);print(route,'heads/layers',heads,layers,'width',e,'account',r['account'],flush=True)
            routes.append(out)
        if not a.route:assert routes[0]==routes[1]
    print('PASS cached factorized kernel: exact uncached identity across changing latent/time and wide text')
if __name__=='__main__':main()
