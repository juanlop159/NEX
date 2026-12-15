"""Independent finite differences, pure-rollout control, anchor training and held generation."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_latent_fixture import clips
from neural_latent_oracle import init as mlp_init
from neural_residual_attention_quality_check import checkpoint
from neural_factorized_oracle import init,offsets
from neural_paired_trajectory_oracle import bank,guard
from neural_paired_trajectory_check import near
from neural_semantic_anchor_oracle import anchors,joint,eval_joint

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];visual=checkpoint();visual['mode']=5
    visual['base']['encoder']=mlp_init(12,2,2,91);visual['base']['prior']=mlp_init(8,2,2,51);visual['base']['decoder']=mlp_init(2,2,12,61)
    meta=dict(id='shared-state-control',cfg=[11,5,2,2,7,2,3],merge_count=0,sizes=[1,1,1])
    c=[8,4,2,2,2,1,1,3];w=init(c,73);w[-4:]=[.08,-.12,.15,.1]
    ck=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=w)
    def data(conditions,reverse=False):
        j=clips(conditions,frames=2,w=4,h=2);j.pop('conditions_q1000')
        ctx=[[1.,0.,0.,0.,0.,1.,0.,0.,0.,0.,1.,0.],[1.,0.,0.,0.,0.,0.,0.,1.,0.,0.,1.,0.]]
        if reverse:ctx.reverse()
        j.update(schema='nex-token-clips/1',encoder=meta,contexts=ctx);return j
    train=data([(-1,-1),(1,1)]);held=data([(-.5,.5),(.5,-.5)])
    confirmation=data([(-.75,.25),(.25,-.75)],True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);model=d/'factorized-flow.json';model.write_text(json.dumps(ck));raw=model.read_bytes()
        tr=d/'token-training.json';ho=d/'token-heldout.json';co=d/'token-confirmation.json'
        fit=d/'anchor-factorized-flow.json';rep=d/'semantic-anchor-training.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            tr.write_text(json.dumps(train));ho.unlink(missing_ok=True);co.unlink(missing_ok=True)
            rows=bank(ck,train,211,1);aa=anchors(ck,rows);assert len(aa)==2 and aa[0][1]!=aa[1][1]
            maxerr=0.;grads=[]
            for method,weight in ((0,0),(1,.75)):
                args=(2,method,.75,1,.5,weight)
                q=json.loads(call(route,'creator_semantic_anchor_gradient.nex',211,2,method,750,1000,500,int(1000*weight)).stdout)
                near(q['metrics'],joint(ck,rows,aa,*args)[0]);assert len(q['grad'])==len(w)
                if weight==0:
                    prior=json.loads(call(route,'creator_paired_trajectory_gradient.nex',211,2,method,750,1000,500).stdout)
                    assert q['grad']==prior['grad'] and q['metrics'][1:14]==prior['metrics']
                indices={0,7,len(w)-1,len(w)-4}
                for _,_,off in offsets(c):indices.update((off,off+c[3],off+2*c[3],off+3*c[3]))
                for i in sorted(indices):
                    old=w[i];eps=1e-5;w[i]=old+eps;plus=joint(ck,rows,aa,*args)[0][0]
                    w[i]=old-eps;minus=joint(ck,rows,aa,*args)[0][0];w[i]=old
                    err=abs(q['grad'][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err);assert err<2e-7,(method,i,err)
                grads.append(q)
            args=(211,1,1,750,1000,500,750,1,25,1)
            fit.unlink(missing_ok=True);rep.unlink(missing_ok=True)
            call(route,'creator_semantic_anchor_train.nex',-1,*args,0,0);assert not fit.exists() and not rep.exists()
            call(route,'creator_semantic_anchor_train.nex',0,*args,0,0)
            rawfit=fit.read_bytes();rawreport=rep.read_bytes();t=json.loads(rawfit);hist=json.loads(rawreport)['metrics']
            assert t['base']==visual and t['encoder']==meta and t['config']==c
            assert len(hist)==2 and hist[1][0]<hist[0][0]
            params=(1,1,.75,1,.5,.75)
            near(hist[0],joint(ck,rows,aa,*params)[0]);near(hist[1],joint(t,rows,aa,*params)[0])
            call(route,'creator_semantic_anchor_train.nex',0,*args,1,0)
            guarded=fit.read_bytes();guardreport=rep.read_bytes();g=json.loads(guarded);gh=json.loads(guardreport)['metrics']
            before=joint(ck,rows,aa,*params);after=joint(g,rows,aa,*params)
            near(gh[1],after[0]);assert guard(before[1],after[1],1e-10) and guard(before[2],after[2],1e-10)
            fit.write_bytes(rawfit);rep.write_bytes(rawreport);ho.write_text(json.dumps(held));co.write_text(json.dumps(confirmation));ev=[]
            for split,ds,seed in ((1,held,9182),(2,confirmation,311)):
                path=d/('semantic-anchor-heldout.json' if split==1 else 'semantic-anchor-confirmation.json')
                call(route,'creator_semantic_anchor_eval.nex',0,split,seed,1,1,750,1000,500,750)
                out=path.read_bytes();actual=json.loads(out);want=eval_joint(ck,t,bank(ck,ds,seed,2),*params)
                for key,value in want.items():near(actual[key],value)
                ev.append(out);print(route,'split',split,'free and teacher metrics',actual,flush=True)
            bad=dict(held,contexts=[held['contexts'][0]]*2);ho.write_text(json.dumps(bad))
            q=run(exe,route,'creator_semantic_anchor_eval.nex',d,0,1,9182,1,1,750,1000,500,750)
            assert q.returncode!=0 and (d/'semantic-anchor-heldout.json').read_bytes()==ev[0]
            assert model.read_bytes()==raw and fit.read_bytes()==rawfit
            routes.append((grads,rawfit,rawreport,guarded,guardreport,ev))
            print(route,'max gradient error',maxerr,'joint train',hist,'guarded',gh,flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS shared-state anchor objective: finite differences, exact weight-zero control, dual guard and held counterfactuals')
if __name__=='__main__':main()
