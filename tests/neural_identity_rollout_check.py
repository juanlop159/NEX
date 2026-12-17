"""Independent full-trajectory identity objective and guarded training regression."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_residual_attention_quality_check import checkpoint
from neural_latent_oracle import init as mlp_init
from neural_factorized_oracle import init,offsets
from neural_paired_trajectory_oracle import bank,decode,guard,loss
from neural_paired_trajectory_check import near
from neural_motion_rollout_check import motion_loss
from neural_motion_stencil_check import oracle as motion_oracle
from neural_identity_correspondence_check import fixture,oracle

def objective(ck,rows,ta,tb,steps,method,weights):
    spatial,temporal,pair,accel,mixed,*identity=weights
    base,motion=motion_loss(ck,rows,steps,method,spatial,temporal,pair,accel,mixed)
    ids=[0.]*3;details=[]
    for l,start,x,y,a,b in rows:
        p=decode(ck,a,l,start,steps,method,1);q=decode(ck,b,l,start,steps,method,1)
        dims=(l['frames'],l['width'],l['height'],identity)
        ma=oracle(p,x,ta,*dims)[0];mb=oracle(q,y,tb,*dims)[0]
        details.append((ma,mb))
        for i in range(3):ids[i]+=(ma[i]+mb[i])/(2*len(rows))
    total=base[0]+sum(a*b for a,b in zip(ids,identity))
    return [total,*base,*motion,*ids],details

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=pathlib.Path)
    p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    f,w,h,tracks,target,swap,_=fixture()
    visual=checkpoint();visual['mode']=5
    visual['base']['encoder']=mlp_init(12,2,2,91)
    visual['base']['prior']=mlp_init(8,2,2,51)
    visual['base']['decoder']=mlp_init(2,2,12,61)
    meta=dict(id='identity-reappearance-control',cfg=[11,5,2,2,7,2,3],merge_count=0,sizes=[1,1,1])
    c=[8,4,2,2,2,1,1,3];weights=init(c,73);weights[-4:]=[.08,-.12,.15,.1]
    ck=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=weights)
    data=dict(schema='nex-token-clips/1',encoder=meta,clips=2,frames=f,width=w,height=h,
              contexts=[[1.,0.,0.,0.]*3,[0.,1.,0.,0.]*3],
              rgb8=[round(127.5*(1+x)) for x in target+swap])
    rows=bank(ck,data,211,1)
    policy=(.75,1.,.5,.7,1.25,.5,.75,1.25);qpolicy=tuple(round(1000*v) for v in policy)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        inputs={d/'factorized-flow.json':ck,d/'token-training.json':data,
                d/'identity-tracks.json':dict(schema='nex-identity-tracks/1',a=tracks,b=tracks)}
        for path,value in inputs.items():path.write_text(json.dumps(value))
        frozen={path:path.read_bytes() for path in inputs}
        results=[]
        for route in ((a.route,) if a.route else ('run','interpret')):
            def call(tool,*args):
                q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr)
                return json.loads(q.stdout)
            out=[]
            # Full checkpoint-backed parity: gradient and evaluation-only
            # paths, Euler and Heun, with each auxiliary objective disabled
            # independently and a multi-pair bank with repeated noise.
            for method in (0,1):
                for grad in (0,1):
                    for motion,identity in ((qpolicy[3:5],qpolicy[5:]),((0,0),qpolicy[5:]),(qpolicy[3:5],(0,0,0))):
                        shared=call('creator_identity_shared_check.nex',211,2,method,*qpolicy[:3],*motion,*identity,grad,1)
                        assert shared['schema']=='nex-identity-shared-check/1' and shared['comparisons']>0
                        assert shared['joint_comparisons']>0 and len(shared['joint_grad'])==len(weights)
                        if not grad:assert shared['joint_grad']==[0]*len(weights)
                shared=call('creator_identity_shared_check.nex',211,1,method,*qpolicy,1,2)
                assert shared['comparisons']>0 and shared['joint_comparisons']>0
            for method in (0,1):
                args=(211,2,method,*qpolicy)
                q=call('creator_identity_rollout_gradient.nex',*args)
                joint=call('creator_identity_shared_check.nex',*args,1,1)['joint_grad']
                near(joint,q['grad'])
                want,_=objective(ck,rows,tracks,tracks,2,method,policy)
                near(q['metrics'],want);assert len(q['grad'])==len(weights)
                zero=call('creator_identity_rollout_gradient.nex',*args[:-3],0,0,0)
                old=call('creator_motion_rollout_gradient.nex',*args[:-3])
                assert zero['grad']==old['grad']
                assert zero['metrics']==[old['metrics'][0],*old['metrics'],*old['motion'],0,0,0]
                indices={0,7,len(weights)-1,len(weights)-4}
                for _,_,off in offsets(c):indices.update((off,off+c[3],off+2*c[3],off+3*c[3]))
                for i in sorted(indices):
                    v=weights[i];eps=1e-5
                    try:
                        weights[i]=v+eps;plus=objective(ck,rows,tracks,tracks,2,method,policy)[0][0]
                        weights[i]=v-eps;minus=objective(ck,rows,tracks,tracks,2,method,policy)[0][0]
                    finally:weights[i]=v
                    numeric=(plus-minus)/(2*eps)
                    assert abs(q['grad'][i]-numeric)<2e-7,(method,i)
                    assert abs(joint[i]-numeric)<2e-7,('joint',method,i)
                out.append(q)
            fit=d/'identity-factorized-flow.json';report=d/'identity-training.json'
            fit.unlink(missing_ok=True);report.unlink(missing_ok=True)
            args=(211,1,1,*qpolicy,1,25,1)
            call('creator_identity_train.nex',-1,*args)
            assert not fit.exists() and not report.exists()
            actual=call('creator_identity_train.nex',0,*args);fitted=json.loads(fit.read_bytes())
            assert actual==json.loads(report.read_bytes())
            assert fitted['base']==visual and fitted['encoder']==meta and fitted['config']==c
            before,bd=objective(ck,rows,tracks,tracks,1,1,policy)
            after,ad=objective(fitted,rows,tracks,tracks,1,1,policy)
            near(actual['metrics'],[before,after]);assert after[0]<=before[0]+1e-10
            assert all(v<=u+1e-10 for br,ar in zip(bd,ad) for b,a0 in zip(br,ar) for u,v in zip(b,a0))
            hist_args=(1,1,*policy[:3])
            assert guard(loss(ck,rows,*hist_args)[1],loss(fitted,rows,*hist_args)[1],1e-10)
            for l,start,x,y,ca,cb in rows:
                dims=(l['frames'],l['width'],l['height'],*policy[3:5])
                u=decode(ck,ca,l,start,1,1,1);v=decode(ck,cb,l,start,1,1,1)
                p=decode(fitted,ca,l,start,1,1,1);q=decode(fitted,cb,l,start,1,1,1)
                delta=lambda a,b:[i-j for i,j in zip(a,b)]
                for old,new,ref in ((u,p,x),(v,q,y),(delta(u,v),delta(p,q),delta(x,y))):
                    assert all(a<=b+1e-10 for a,b in zip(motion_oracle(new,ref,*dims)[0],motion_oracle(old,ref,*dims)[0]))
            if actual['accepted_rate']==[0]:assert fitted['weights']==weights
            assert all(path.read_bytes()==raw for path,raw in frozen.items())
            out.append((actual,fitted));results.append(out)
        if len(results)==2:assert results[0]==results[1]
    print('PASS identity rollout: Euler/Heun parameter VJP, zero identity, guarded updates and immutable inputs')
if __name__=='__main__':main()
