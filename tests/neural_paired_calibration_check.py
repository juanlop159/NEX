"""Offline paired RGB8 calibration: independent oracle and strict neutral fallback."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_latent_fixture import clips
from neural_latent_oracle import init as mlp_init
from neural_residual_attention_quality_check import checkpoint
from neural_factorized_oracle import init
from neural_paired_trajectory_oracle import bank,select,confirm
from neural_paired_trajectory_check import near

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];visual=checkpoint();visual['mode']=5
    visual['base']['prior']=mlp_init(8,2,2,51);visual['base']['decoder']=mlp_init(2,2,12,61)
    meta=dict(id='paired-calibration-control',cfg=[11,5,2,2,7,2,3],merge_count=0,sizes=[1,1,1])
    c=[8,4,2,2,2,1,1,3];w=init(c,73)
    base=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=w)
    trained=w[:];trained[-4:]=[.08,-.12,.15,.1];fit=dict(base,weights=trained)
    def data(conditions,reverse=False):
        j=clips(conditions,frames=2,w=4,h=2);j.pop('conditions_q1000')
        contexts=[[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.],[1.,0.,0.,0.,0.,0.,0.,1.,0.,0.,1.,0.]]
        if reverse:contexts.reverse()
        j.update(schema='nex-token-clips/1',encoder=meta,contexts=contexts);return j
    calibration=data([(-.5,.5),(.5,-.5)])
    confirmation=data([(-.75,.25),(.25,-.75)],True)
    args=(1,1,.75,1,.5)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'factorized-flow.json';f=d/'paired-factorized-flow.json';cal=d/'token-calibration.json';co=d/'token-confirmation.json'
        cr=d/'paired-trajectory-calibration.json';rr=d/'paired-trajectory-calibration-confirmation.json'
        b.write_text(json.dumps(base));raw=b.read_bytes()
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            results=[]
            for candidate in (base,fit):
                f.write_text(json.dumps(candidate));frozen=f.read_bytes()
                cal.write_text(json.dumps(calibration));co.unlink(missing_ok=True);cr.unlink(missing_ok=True)
                ca=(9182,1,1,750,1000,500)
                call(route,'creator_paired_trajectory_calibrate.nex',-1,*ca);assert not cr.exists()
                call(route,'creator_paired_trajectory_calibrate.nex',0,*ca)
                out=cr.read_bytes();got=json.loads(out);want=select(base,candidate,bank(base,calibration,9182,2),*args)
                assert got['schema']=='nex-paired-trajectory-calibration/1' and got['choice_q1000']==want['choice_q1000']
                for key in ('neutral','prior','trials'):near(got[key],want[key])
                if candidate is base:assert got['choice_q1000']==0
                choice=got['choice_q1000'];cal.unlink();co.write_text(json.dumps(confirmation));rr.unlink(missing_ok=True)
                cf=(311,1,1,750,1000,500,choice)
                call(route,'creator_paired_trajectory_confirm.nex',-1,*cf);assert not rr.exists()
                call(route,'creator_paired_trajectory_confirm.nex',0,*cf)
                prior=rr.read_bytes();got=json.loads(prior);want=confirm(base,candidate,bank(base,confirmation,311,2),*args,choice)
                assert got['schema']=='nex-paired-trajectory-calibration-confirmation/1' and got['choice_q1000']==choice
                for key in ('neutral','prior','chosen','guard_pass'):near(got[key],want[key])
                q=run(exe,route,'creator_paired_trajectory_confirm.nex',d,0,*cf[:-1],123)
                assert q.returncode!=0 and rr.read_bytes()==prior
                assert cr.read_bytes()==out and b.read_bytes()==raw and f.read_bytes()==frozen
                print(route,'identical candidate',candidate is base,'choice',choice,'confirmation guards',got['guard_pass'],flush=True)
                results.append((out,prior))
            routes.append(results)
        if not a.route:assert routes[0]==routes[1]
    print('PASS paired calibration: neutral fallback, independent quantized scores, disjoint confirmation and preserved reports')
if __name__=='__main__':main()
