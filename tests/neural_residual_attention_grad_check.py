"""Check every parameter and feature derivative in all five attention modes."""
import argparse,json,pathlib,tempfile,math
from film_test_io import run
from neural_residual_attention_oracle import attention,allowed,init

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);outputs=[];maxerr=0
    n,d,head,z,per=4,3,2,2,2
    with tempfile.TemporaryDirectory() as tmp:
        for route in ((a.route,) if a.route else ('run','interpret')):
            route_out=[]
            for mode in range(1,6):
                q=run(exe,route,'creator_residual_attention_gradient.nex',pathlib.Path(tmp),mode);assert q.returncode==0,q.stderr
                g=json.loads(q.stdout);route_out.append(g)
                assert g['schema']=='nex-attention-gradient/1'
                w=init(d,head,z,113)
                for i in range(3*head*d,len(w)):w[i]=(i-3*head*d+1)/10
                flat=[(i%7-3)/5 for i in range(n*d)];dy=[(i%5-2)/4 for i in range(n*z)]
                assert all(abs(a-b)<1e-14 for a,b in zip(g['weights'],w));assert g['x']==flat and g['dy']==dy
                def calculate():
                    return attention(w,[flat[i*d:(i+1)*d] for i in range(n)],n,d,head,z,per,mode)
                p,y=calculate()
                for key,want in (('prob',p),('output',y)):
                    assert len(g[key])==len(want) and all(abs(a-b)<1e-12 for a,b in zip(g[key],want))
                for i in range(n):
                    assert abs(sum(p[i*n:(i+1)*n])-1)<1e-12
                    for j in range(n):
                        if not allowed(i,j,per,mode):assert g['prob'][i*n+j]==0
                def loss():return math.fsum(a*b for a,b in zip(calculate()[1],dy))
                for arr,key in ((w,'grad'),(flat,'dx')):
                    assert len(g[key])==len(arr)
                    for i in range(len(arr)):
                        v=arr[i];eps=1e-5;arr[i]=v+eps;plus=loss();arr[i]=v-eps;minus=loss();arr[i]=v
                        err=abs(g[key][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err);assert err<2e-8,(mode,key,i,err)
                if mode<=2:assert g['grad'][:2*head*d]==[0]*(2*head*d)
                else:assert any(abs(v)>1e-8 for v in g['grad'][:2*head*d])
            outputs.append(route_out)
        if not a.route:assert outputs[0]==outputs[1]
    print('PASS attention gradient: five masks, 170 weight/feature finite differences per route, max error',maxerr)
if __name__=='__main__':main()
