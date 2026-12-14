"""Full-stack finite differences, multiple heads/layers and spatial/temporal isolation."""
import argparse,json,pathlib,tempfile,math
from film_test_io import run
from neural_factorized_oracle import init,residual,rows,offsets,size
from neural_caption_adapter_oracle import unit

def near(a,b,eps=1e-9):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b)),(a,b)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];maxerr=0.
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'factorized-kernel.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            outputs=[]
            for c,n,per,t in (([4,3,2,2,2,1,1,3],4,2,.25),([4,3,2,3,2,2,2,4],4,2,.7),([4,3,2,2,2,2,1,3],1,1,0.)):
                di,e,z,h,head,heads,layers,ff=c;w=init(c,71)
                w[-h*z:]=[(i%5-2)/9 for i in range(h*z)]
                for l,k,off in offsets(c):
                    w[off:off+3*h]=[(i%5-2)/30 for i in range(3*h)]
                x=[(i%7-3)/5 for i in range(n*di)];ctx=[v for i in range(3) for v in unit([(i*3+j+1)/7 for j in range(e)])]
                dy=[(i%5-2)/4 for i in range(n*z)]
                settings=dict(schema='nex-factorized-kernel/1',config=c,tokens=n,per_frame=per,time=t,weights=w,x=x,context=ctx,dy=dy)
                job.write_text(json.dumps(settings));q=run(exe,route,'creator_factorized_kernel.nex',d);assert q.returncode==0,q.stderr
                r=json.loads(q.stdout);assert r['schema']=='nex-factorized-kernel-result/1'
                def output():return residual(w,rows(x,di),rows(ctx,e),c,n,per,t)
                near(r['y'],output())
                def loss():return math.fsum(a*b for a,b in zip(output(),dy))
                for arr,key in ((w,'grad'),(x,'dx')):
                    assert len(r[key])==len(arr)
                    if key=='dx' or layers==1 and heads==1:indices=range(len(arr))
                    else:
                        from neural_factorized_oracle import part_size
                        indices={0,di*h-1,len(w)-1,len(w)-h*z}
                        for l,k,off in offsets(c):
                            indices.update((off,off+h,off+2*h,off+3*h,off+part_size(c,k)-1))
                            if k<3:
                                width=(part_size(c,k)-3*h)//heads
                                for head_id in range(heads):
                                    first=off+3*h+head_id*width
                                    indices.update((first,first+head*h,first+width-1))
                        indices=sorted(indices)
                    for i in indices:
                        old=arr[i];eps=1e-5;arr[i]=old+eps;plus=loss();arr[i]=old-eps;minus=loss();arr[i]=old
                        err=abs(r[key][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err);assert err<2e-7,(c,key,i,err)
                outputs.append(r)
                print(route,'heads/layers',heads,layers,'parameters',size(c),'tokens',n,flush=True)
                zero=dict(settings,weights=init(c,71));job.write_text(json.dumps(zero))
                q=run(exe,route,'creator_factorized_kernel.nex',d);assert q.returncode==0,q.stderr
                r=json.loads(q.stdout);assert r['y']==[0]*len(dy) and r['dx']==[0]*len(x)
                assert r['grad'][:-h*z]==[0]*(len(w)-h*z)
            job.write_text(json.dumps(dict(settings,time=1.1)));q=run(exe,route,'creator_factorized_kernel.nex',d);assert q.returncode!=0
            routes.append(outputs)
        if not a.route:assert routes[0]==routes[1]
    print('PASS factorized stack: independent forward, all/sampled gradients, zero readout, max finite difference',maxerr)
if __name__=='__main__':main()
