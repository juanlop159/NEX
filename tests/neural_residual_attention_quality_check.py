"""Independent calibration/confirmation control: known beneficial and harmful residuals."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_latent_oracle import init as mlp_init
from neural_residual_attention_oracle import sample
from neural_latent_joint_oracle import pixel_metrics

def checkpoint():
    z=h=ph=a=2;d=z+6
    base=dict(schema='nex-latent-flow/1',hidden=h,latent=z,prior_hidden=ph,
              encoder=[0.]*(h*13+z*(h+1)),decoder=[0.]*(h*(z+1)+12*(h+1)),
              prior=[0.]*(ph*(d+1)+z*(ph+1)))
    base['decoder'][0]=1
    for i in range(12):base['decoder'][h*(z+1)+i*(h+1)]=.8
    weights=[0.]*(3*a*d+a*z);weights[2*a*d+z+1]=1;weights[3*a*d]=1
    return dict(schema='nex-residual-attention-flow/1',attention=a,mode=2,base=base,weights=weights)

def dataset(ck,cond,seed,gain):
    # Deliberately constructed scoring controls, not generalization evidence.
    rgb=sample(ck,2,2,2,cond,seed,4,1,gain)[1]
    return dict(schema='nex-latent-clips/1',clips=1,frames=2,width=2,height=2,conditions_q1000=cond,rgb8=rgb)

def score(ck,job,seeds,gain):
    return [[0,s,*pixel_metrics(sample(ck,2,2,2,job['conditions_q1000'],s,4,1,gain)[1],job['rgb8'],2,2,2)] for s in seeds]

def guard(base,trial):
    return int(all(y[2]<=x[2] and y[3]<=x[3] for x,y in zip(base,trial)))

def select(ck,job,seeds):
    base=score(ck,job,seeds,0);trials=[];best=0;loss=sum(sum(x[2:]) for x in base)
    for g in range(0,1001,250):
        r=score(ck,job,seeds,g/1000);s=[sum(x[k] for x in r) for k in (2,3)]
        passed=guard(base,r);trials.append([g,passed,*s])
        if passed and sum(s)<loss:best=g;loss=sum(s)
    return best,trials

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);ck=checkpoint();seeds=(123,124);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);model=d/'residual-attention.json';model.write_text(json.dumps(ck));raw=model.read_bytes()
        cal=d/'latent-calibration.json';confirm=d/'latent-confirmation.json';cr=d/'attention-calibration-report.json';rr=d/'attention-confirmation-report.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            results=[]
            for target_gain in (1,0):
                # Use two nearby but distinct seeds; first seed exactly matches the constructed control.
                job=dataset(ck,[1000,0],seeds[0],target_gain)
                cal.write_text(json.dumps(job));confirm.unlink(missing_ok=True);cr.unlink(missing_ok=True)
                best,trials=select(ck,job,seeds)
                q=run(exe,route,'creator_residual_attention_calibrate.nex',d,-1,*seeds,4,1)
                assert q.returncode==0 and not cr.exists(),q.stderr
                q=run(exe,route,'creator_residual_attention_calibrate.nex',d,0,*seeds,4,1);assert q.returncode==0,q.stderr
                r=json.loads(cr.read_bytes());assert r==dict(schema='nex-residual-attention-calibration/1',gain_q1000=best,trials=trials)
                if target_gain==0:assert best==0
                # Calibration file must not be required by the separate confirmation command.
                frozen=cr.read_bytes();cal.unlink()
                job=dataset(ck,[750,-500],311,target_gain);confirm.write_text(json.dumps(job));rr.unlink(missing_ok=True)
                args=(311,312,4,1,best)
                q=run(exe,route,'creator_residual_attention_score.nex',d,-1,*args);assert q.returncode==0 and not rr.exists(),q.stderr
                q=run(exe,route,'creator_residual_attention_score.nex',d,0,*args);assert q.returncode==0,q.stderr
                b=score(ck,job,args[:2],0);t=score(ck,job,args[:2],best/1000)
                assert json.loads(rr.read_bytes())==dict(schema='nex-residual-attention-confirmation/1',gain_q1000=best,base=b,trial=t,guard_pass=guard(b,t))
                assert cr.read_bytes()==frozen and model.read_bytes()==raw
                prior=rr.read_bytes()
                q=run(exe,route,'creator_residual_attention_score.nex',d,0,311,311,4,1,best)
                assert q.returncode!=0 and rr.read_bytes()==prior
                results.append((frozen,prior));print(route,'constructed target gain',target_gain,'selected gain',best,'trials',trials,flush=True)
            routes.append(results)
        if not a.route:assert routes[0]==routes[1]
    print('PASS independent calibration/confirmation scoring, safe fallback, separate files and immutable checkpoint')
if __name__=='__main__':main()
