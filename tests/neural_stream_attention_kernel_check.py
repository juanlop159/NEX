"""Dense independent oracle, finite differences and sparse larger-layout controls."""
import argparse,json,pathlib,tempfile,math
from film_test_io import run
from neural_residual_attention_oracle import attention,init

def near(a,b,eps=1e-10):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b))

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];err=0.
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job=d/'stream-attention-kernel.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            outputs=[]
            for n,per,mode in [(4,2,m) for m in range(1,6)]+[(128,32,3),(256,64,4),(256,64,5)]:
                dd=3;head=z=2;w=init(dd,head,z,113)
                for i in range(3*head*dd,len(w)):w[i]=(i-3*head*dd+1)/10
                x=[(i%7-3)/5 for i in range(n*dd)];dy=[(i%5-2)/4 for i in range(n*z)]
                settings=dict(schema='nex-stream-attention-kernel/1',tokens=n,features=dd,attention=head,latent=z,per_frame=per,mode=mode,weights=w,x=x,dy=dy)
                job.write_text(json.dumps(settings))
                q=run(exe,route,'creator_stream_attention_kernel.nex',d)
                assert q.returncode==0,q.stderr
                r=json.loads(q.stdout);assert r['schema']=='nex-stream-attention-result/1'
                def output():return attention(w,[x[i*dd:(i+1)*dd] for i in range(n)],n,dd,head,z,per,mode)[1]
                near(r['y'],output())
                count=1 if mode==1 else per if mode==4 else n//per if mode==5 else n
                assert r['account']==[n*n,count,2*count,4*n*head+n*z,n*count,n*n]
                if n==4:
                    dense=run(exe,route,'creator_residual_attention_gradient.nex',d,mode)
                    assert dense.returncode==0,dense.stderr
                    dense=json.loads(dense.stdout)
                    near(r['y'],dense['output']);near(r['dx'],dense['dx']);near(r['grad'],dense['grad'])
                def loss():return math.fsum(a*b for a,b in zip(output(),dy))
                for arr,key in ((w,'grad'),(x,'dx')):
                    indices=range(len(arr)) if n==4 else sorted({0,len(arr)//2,len(arr)-1})
                    for i in indices:
                        old=arr[i];eps=1e-5;arr[i]=old+eps;plus=loss();arr[i]=old-eps;minus=loss();arr[i]=old
                        delta=abs(r[key][i]-(plus-minus)/(2*eps));err=max(err,delta);assert delta<2e-7,(n,mode,key,i,delta)
                outputs.append(r)
                print(route,'tokens',n,'mask',mode,'logical allocation/work',r['account'],flush=True)
            job.write_text(json.dumps(dict(settings,per_frame=3)))
            q=run(exe,route,'creator_stream_attention_kernel.nex',d);assert q.returncode!=0
            routes.append(outputs)
        if not a.route:assert routes[0]==routes[1]
    print('PASS streamed attention: dense parity, all small gradients, larger sampled gradients and mask controls; max error',err)
if __name__=='__main__':main()
