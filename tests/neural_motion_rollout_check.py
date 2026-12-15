"""Motion-aware full trajectory: independent decoded oracle and parameter VJP."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_latent_fixture import clips
from neural_latent_oracle import init as mlp_init
from neural_residual_attention_quality_check import checkpoint
from neural_factorized_oracle import init,offsets
from neural_paired_trajectory_oracle import bank,decode,loss
from neural_paired_trajectory_check import near
from neural_motion_stencil_check import oracle

def motion_loss(ck,rows,steps,method,spatial,temporal,pair,accel,mixed):
    metrics=loss(ck,rows,steps,method,spatial,temporal,pair)[0]
    motion=[0.]*6
    for layout,start,x,y,a,b in rows:
        p=decode(ck,a,layout,start,steps,method,1)
        q=decode(ck,b,layout,start,steps,method,1)
        dims=(layout['frames'],layout['width'],layout['height'],accel,mixed)
        ma=oracle(p,x,*dims)[0];mb=oracle(q,y,*dims)[0]
        md=oracle([u-v for u,v in zip(p,q)],[u-v for u,v in zip(x,y)],*dims)[0]
        for i in range(3):
            motion[i]+=(ma[i]+mb[i])/2/len(rows)
            motion[i+3]+=md[i]/len(rows)
    metrics[0]+=accel*(motion[0]+pair*motion[3])+mixed*(motion[1]+motion[2]+pair*(motion[4]+motion[5]))
    return metrics,motion

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path)
    p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    visual=checkpoint();visual['mode']=5
    visual['base']['encoder']=mlp_init(12,2,2,91)
    visual['base']['prior']=mlp_init(8,2,2,51)
    visual['base']['decoder']=mlp_init(2,2,12,61)
    meta=dict(id='motion-stencil-control',cfg=[11,5,2,2,7,2,3],merge_count=0,sizes=[1,1,1])
    c=[8,4,2,2,2,1,1,3];w=init(c,73);w[-4:]=[.08,-.12,.15,.1]
    ck=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=w)
    data=clips([(-1,-1),(1,1)],frames=3,w=4,h=2);data.pop('conditions_q1000')
    data.update(schema='nex-token-clips/1',encoder=meta,contexts=[
        [1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.],
        [1.,0.,0.,0.,0.,0.,0.,1.,0.,0.,1.,0.]])
    rows=bank(ck,data,211,1)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);model=d/'factorized-flow.json';model.write_text(json.dumps(ck))
        source=d/'token-training.json';source.write_text(json.dumps(data));original=model.read_bytes(),source.read_bytes()
        outputs=[]
        for route in ((a.route,) if a.route else ('run','interpret')):
            def call(tool,*args):
                q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr)
                return json.loads(q.stdout)
            route_outputs=[]
            for method in (0,1):
                args=(211,2,method,750,1000,500)
                zero=call('creator_motion_rollout_gradient.nex',*args,0,0)
                old=call('creator_paired_trajectory_gradient.nex',*args)
                assert zero['metrics']==old['metrics'] and zero['grad']==old['grad'] and zero['motion']==[0]*6
                q=call('creator_motion_rollout_gradient.nex',*args,700,1250)
                params=(2,method,.75,1,.5,.7,1.25)
                expected,m=motion_loss(ck,rows,*params)
                near(q['metrics'],expected);near(q['motion'],m)
                assert len(q['grad'])==len(w) and q['metrics'][0]>zero['metrics'][0]
                indices={0,7,len(w)-1,len(w)-4}
                for _,_,off in offsets(c):indices.update((off,off+c[3],off+2*c[3],off+3*c[3]))
                maxerr=0.
                for i in sorted(indices):
                    oldw=w[i];eps=1e-5
                    try:
                        w[i]=oldw+eps;plus=motion_loss(ck,rows,*params)[0][0]
                        w[i]=oldw-eps;minus=motion_loss(ck,rows,*params)[0][0]
                    finally:w[i]=oldw
                    err=abs(q['grad'][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err)
                    assert err<2e-7,(method,i,err)
                print(route,method,'max parameter gradient error',maxerr,flush=True)
                route_outputs.append(q)
            # Actual guarded training: accept only an improving objective with no
            # per-target or pair metric regression, or leave weights untouched.
            fit=d/'motion-factorized-flow.json';report=d/'motion-training.json'
            fit.unlink(missing_ok=True);report.unlink(missing_ok=True)
            args=(211,1,1,750,1000,500,700,1250,1,25,1,1,0)
            call('creator_motion_train.nex',-1,*args)
            assert not fit.exists() and not report.exists()
            call('creator_motion_train.nex',0,*args)
            fitted=json.loads(fit.read_text());result=json.loads(report.read_text())
            assert fitted['base']==visual and fitted['encoder']==meta and fitted['config']==c
            params=(1,1,.75,1,.5,.7,1.25)
            before,mb=motion_loss(ck,rows,*params);after,ma=motion_loss(fitted,rows,*params)
            near(result['metrics'][0],before+mb);near(result['metrics'][1],after+ma)
            assert after[0]<=before[0]+1e-10
            for layout,start,x,y,ca,cb in rows:
                dims=(layout['frames'],layout['width'],layout['height'],.7,1.25)
                u=decode(ck,ca,layout,start,1,1,1);v=decode(ck,cb,layout,start,1,1,1)
                p=decode(fitted,ca,layout,start,1,1,1);q=decode(fitted,cb,layout,start,1,1,1)
                delta=lambda a,b:[i-j for i,j in zip(a,b)]
                for old,new,target in ((u,p,x),(v,q,y),(delta(u,v),delta(p,q),delta(x,y))):
                    prev=oracle(old,target,*dims)[0];cur=oracle(new,target,*dims)[0]
                    assert all(a<=b+1e-10 for a,b in zip(cur,prev))
            if result['accepted_rate']==[0]:assert fitted['weights']==w
            route_outputs.append((fitted,result))
            outputs.append(route_outputs)
        if len(outputs)==2:assert outputs[0]==outputs[1]
        assert (model.read_bytes(),source.read_bytes())==original
    print('PASS motion-aware trajectory gradient: zero identity, independent RGB and Euler/Heun VJP')

if __name__=='__main__':main()
