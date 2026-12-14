"""Rectangular cross attention: independent forward and finite differences in both domains."""
import argparse,json,pathlib,tempfile,math
from film_test_io import run
from neural_token_cross_oracle import cross,init,rows
def near(a,b,eps=1e-10):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b)),(a,b)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];maxerr=0.
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'token-cross-kernel.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            outputs=[]
            for n,m,dd,e,mode in ((4,3,3,5,0),(4,3,3,5,1),(3,1,3,5,1),(8,5,8,768,1)):
                head=z=2;w=init(dd,e,head,z,113);w[-4:]=[.1,-.2,.3,.4]
                x=[(i%7-3)/5 for i in range(n*dd)];ctx=[(i%11-5)/8 for i in range(m*e)];dy=[(i%5-2)/4 for i in range(n*z)]
                settings=dict(schema='nex-token-cross-kernel/1',visual_tokens=n,text_tokens=m,visual_width=dd,text_width=e,attention=head,latent=z,mode=mode,weights=w,x=x,context=ctx,dy=dy)
                job.write_text(json.dumps(settings));q=run(exe,route,'creator_token_cross_kernel.nex',d);assert q.returncode==0,q.stderr
                r=json.loads(q.stdout);assert r['schema']=='nex-token-cross-kernel-result/1'
                def output():return cross(w,rows(x,dd),rows(ctx,e),head,z,mode)
                near(r['y'],output())
                def loss():return math.fsum(a*b for a,b in zip(output(),dy))
                for arr,key in ((w,'grad'),(x,'dx'),(ctx,'dcontext')):
                    assert len(r[key])==len(arr)
                    indices=range(len(arr)) if e<10 else sorted({0,len(arr)//3,len(arr)//2,len(arr)-1})
                    for i in indices:
                        old=arr[i];eps=1e-5;arr[i]=old+eps;plus=loss();arr[i]=old-eps;minus=loss();arr[i]=old
                        err=abs(r[key][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err);assert err<2e-7,(mode,key,i,err)
                if mode==0 or m==1:
                    near(r['grad'][:head*(dd+e)],[0.]*(head*(dd+e)))
                    near(r['dx'],[0.]*len(x))
                outputs.append(r)
                print(route,'visual/text tokens',n,m,'text width',e,'mode',mode,flush=True)
            job.write_text(json.dumps(dict(settings,text_tokens=0)));q=run(exe,route,'creator_token_cross_kernel.nex',d);assert q.returncode!=0
            routes.append(outputs)
        if not a.route:assert routes[0]==routes[1]
    print('PASS rectangular token cross attention, both input gradients and wide feature case; max finite difference',maxerr)
if __name__=='__main__':main()
