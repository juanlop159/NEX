"""Constructed positive selection control. No learned semantics or visual quality claim."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_residual_attention_quality_check import checkpoint
from neural_factorized_oracle import size,offsets
from neural_paired_trajectory_oracle import bank,select,confirm
from neural_paired_trajectory_check import near

def fixture():
    visual=checkpoint();visual['mode']=5;visual['weights']=[0.]*len(visual['weights'])
    # Identical RGB output channels, monotone saturated decoder; zero base velocity.
    for i in range(12):visual['base']['decoder'][6+i*3]=2.
    meta=dict(id='positive-selection-control',cfg=[11,5,2,2,7,2,3],merge_count=0,sizes=[1,1,1])
    c=[8,4,2,2,2,1,1,3];w=[0.]*size(c)
    base=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=w)
    fit=w[:];h,e,a=c[3],c[1],c[4];off=next(o for _,k,o in offsets(c) if k==2)+3*h
    # Q=K=0; value is first text coordinate, output maps it to first hidden channel.
    fit[off+a*(h+e)]=1.;fit[off+a*(h+2*e)]=1.;fit[-h*c[2]]=8.
    candidate=dict(base,weights=fit)
    def data(f):
        return dict(schema='nex-token-clips/1',encoder=meta,clips=2,frames=f,width=2,height=2,
                    contexts=[[1.,0.,0.,0.]*3,[-1.,0.,0.,0.]*3],rgb8=[255]*(12*f)+[0]*(12*f))
    return base,candidate,data(1),data(2)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);base,fit,cal,co=fixture();args=(1,0,.75,1,.5);routes=[]
    expected=select(base,fit,bank(base,cal,9182,2),*args)
    assert expected['choice_q1000']==250 and expected['trials'][0][1:3]==[1,1] and expected['trials'][0][3]==0
    confirmation=confirm(base,fit,bank(base,co,311,2),*args,250)
    assert confirmation['guard_pass']==[1,1] and confirmation['chosen']==[0.]*13
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'factorized-flow.json';f=d/'paired-factorized-flow.json';c=d/'token-calibration.json';h=d/'token-confirmation.json'
        cr=d/'paired-trajectory-calibration.json';rr=d/'paired-trajectory-calibration-confirmation.json'
        b.write_text(json.dumps(base));f.write_text(json.dumps(fit));frozen=(b.read_bytes(),f.read_bytes())
        for route in ((a.route,) if a.route else ('run','interpret')):
            c.write_text(json.dumps(cal));h.unlink(missing_ok=True)
            q=run(exe,route,'creator_paired_trajectory_calibrate.nex',d,0,9182,1,0,750,1000,500);assert q.returncode==0,q.stderr
            raw=cr.read_bytes();r=json.loads(raw);assert r['choice_q1000']==250
            for k in ('neutral','prior','trials'):near(r[k],expected[k])
            c.unlink();h.write_text(json.dumps(co))
            q=run(exe,route,'creator_paired_trajectory_confirm.nex',d,0,311,1,0,750,1000,500,250);assert q.returncode==0,q.stderr
            prior=rr.read_bytes();r=json.loads(prior);assert r['choice_q1000']==250 and r['guard_pass']==[1,1] and r['chosen']==[0.]*13
            for k in ('neutral','prior','chosen'):near(r[k],confirmation[k])
            assert cr.read_bytes()==raw and (b.read_bytes(),f.read_bytes())==frozen
            routes.append((raw,prior));print(route,'constructed positive choice',250,'confirmation objective',r['chosen'][0],flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS positive calibration branch and distinct-geometry confirmation')
if __name__=='__main__':main()
