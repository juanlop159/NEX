"""Independent quantized caption alignment selection and adversarial wrong-text controls."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_paired_positive_calibration_check import fixture
from neural_paired_trajectory_oracle import bank,score,guard
from neural_paired_trajectory_check import near

def swapped(b):return [(l,s,x,y,c2,c1) for l,s,x,y,c1,c2 in b]
def alignment(m,s):
    margin=s[0][0]-m[0][0];minimum=min(b[0][0]-a[0][0] for a,b in zip(m[1],s[1]))
    return [int(margin>0 and minimum>0 and guard(s[1],m[1])),margin,minimum,len(m[1])]
def select(base,fit,b,*args):
    sb=swapped(b);n=score(base,b,*args,0);p=score(base,b,*args,1);w=score(base,sb,*args,1);ag=alignment(p,w)
    choice=0;best=n[0][0];trials=[]
    if ag[0] and guard(n[1],p[1]) and p[0][0]<best:choice,best=-1,p[0][0]
    for k in range(1,5):
        q=score(fit,b,*args,k/4);s=score(fit,sb,*args,k/4);a=alignment(q,s)
        ng,pg=guard(n[1],q[1]),guard(p[1],q[1]);trials.append([250*k,ng,pg,*a[:3],*q[0],*s[0]])
        if ng and pg and a[0] and q[0][0]<best and q[0][0]<p[0][0]:choice,best=250*k,q[0][0]
    return dict(choice_q1000=choice,neutral=n[0],prior=p[0],prior_swapped=w[0],prior_alignment=ag,trials=trials)
def confirm(base,fit,b,choice,*args):
    sb=swapped(b);n=score(base,b,*args,0);p=score(base,b,*args,1)
    q,s=(n,n) if choice==0 else (p,score(base,sb,*args,1)) if choice==-1 else (score(fit,b,*args,choice/1000),score(fit,sb,*args,choice/1000))
    return dict(choice_q1000=choice,neutral=n[0],prior=p[0],chosen=q[0],swapped=s[0],
                guard_pass=[guard(n[1],q[1]),guard(p[1],q[1])],alignment=alignment(q,s))
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);base,fit,cal,co=fixture();args=(1,0,.75,1,.5);routes=[]
    reverse=dict(fit,weights=fit['weights'][:]);reverse['weights'][-4]*=-1
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'factorized-flow.json';f=d/'paired-factorized-flow.json';c=d/'token-calibration.json';h=d/'token-confirmation.json'
        cr=d/'paired-alignment-calibration.json';rr=d/'paired-alignment-calibration-confirmation.json'
        b.write_text(json.dumps(base));original=b.read_bytes()
        for route in ((a.route,) if a.route else ('run','interpret')):
            results=[]
            for candidate,choice in ((fit,250),(reverse,0),(base,0)):
                f.write_text(json.dumps(candidate));frozen=f.read_bytes();c.write_text(json.dumps(cal));h.unlink(missing_ok=True)
                want=select(base,candidate,bank(base,cal,9182,2),*args);assert want['choice_q1000']==choice
                q=run(exe,route,'creator_paired_alignment_calibrate.nex',d,0,9182,1,0,750,1000,500);assert q.returncode==0,q.stderr
                raw=cr.read_bytes();r=json.loads(raw);assert r['schema']=='nex-paired-alignment-calibration/1' and r['choice_q1000']==choice
                for k in ('neutral','prior','prior_swapped','prior_alignment','trials'):near(r[k],want[k])
                assert r['trials'][0][3]==int(choice>0)
                c.unlink();h.write_text(json.dumps(co))
                # For reversed text, even forcing gain 250 must fail confirmation alignment.
                forced=250 if candidate is reverse else choice
                q=run(exe,route,'creator_paired_alignment_confirm.nex',d,0,311,1,0,750,1000,500,forced);assert q.returncode==0,q.stderr
                prior=rr.read_bytes();r=json.loads(prior);want=confirm(base,candidate,bank(base,co,311,2),forced,*args)
                assert r['schema']=='nex-paired-alignment-calibration-confirmation/1' and r['choice_q1000']==forced
                for k in ('neutral','prior','chosen','swapped','guard_pass','alignment'):near(r[k],want[k])
                assert r['alignment'][0]==int(candidate is fit)
                if candidate is fit:assert r['chosen']==[0.]*13 and r['guard_pass']==[1,1] and r['alignment'][2]>0
                if candidate is reverse:assert r['alignment'][2]<0
                if candidate is base:assert r['alignment'][2]==0
                assert cr.read_bytes()==raw and b.read_bytes()==original and f.read_bytes()==frozen
                results.append((raw,prior));print(route,'choice',choice,'forced',forced,'alignment',r['alignment'],flush=True)
            routes.append(results)
        if not a.route:assert routes[0]==routes[1]
    print('PASS strict paired alignment: positive, inverted caption and neutral controls')
if __name__=='__main__':main()
