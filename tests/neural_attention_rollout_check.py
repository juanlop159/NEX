"""Train through generated clips; check full-trajectory derivatives and held moving-object scores."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_latent_fixture import fixture
from neural_motion_fixture import splits
from neural_attention_rollout_oracle import bank,loss
from neural_residual_attention_oracle import sample
from neural_latent_joint_oracle import pixel_metrics

def near(a,b,eps=1e-9):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b)),(a,b)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held,confirm=splits();_,_,p=fixture()
    p=dict(p,codec_steps=16,prior_steps=20,noise_repeats=1);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);tr=d/'latent-training.json';ho=d/'latent-heldout.json';pol=d/'latent-training-policy.json'
        base=d/'residual-attention.json';fit=d/'rollout-attention.json';rep=d/'attention-rollout-training.json';ev=d/'attention-rollout-heldout.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            tr.write_text(json.dumps(train));pol.write_text(json.dumps(p));ho.unlink(missing_ok=True)
            call(route,'creator_latent_flow_train.nex',0)
            call(route,'creator_residual_attention_train.nex',0,73,4,3,8,500,1)
            raw=base.read_bytes();ck=json.loads(raw);rows=bank(ck,train,211,1)
            q=call(route,'creator_attention_rollout_gradient.nex',211,2,1000);g=json.loads(q.stdout)
            assert g['schema']=='nex-attention-rollout-gradient/1'
            near([g['loss']],[loss(ck,rows,2,1)[0]])
            w=ck['weights'];assert len(w)==len(g['grad']);d0=ck['base']['latent']+6;head=ck['attention'];block=head*d0
            for i in (0,block-1,block,2*block-1,2*block,3*block-1,3*block,len(w)-1):
                old=w[i];eps=1e-5;w[i]=old+eps;plus=loss(ck,rows,2,1)[0];w[i]=old-eps;minus=loss(ck,rows,2,1)[0];w[i]=old
                assert abs(g['grad'][i]-(plus-minus)/(2*eps))<2e-7,(i,g['grad'][i],(plus-minus)/(2*eps))
            fit.unlink(missing_ok=True);rep.unlink(missing_ok=True)
            call(route,'creator_attention_rollout_train.nex',-1,211,2,1000,4,500,1)
            assert not fit.exists() and not rep.exists()
            call(route,'creator_attention_rollout_train.nex',0,211,2,1000,4,500,1)
            trained=fit.read_bytes();t=json.loads(trained);rraw=rep.read_bytes();hist=json.loads(rraw)['loss']
            assert t['base']==ck['base'] and t['mode']==ck['mode'] and t['attention']==ck['attention'] and base.read_bytes()==raw
            assert len(hist)==5 and hist[-1][0]<hist[0][0] and all(b[0]<=a[0] for a,b in zip(hist,hist[1:]))
            near(hist[0],loss(ck,rows,2,1));near(hist[-1],loss(t,rows,2,1))
            call(route,'creator_attention_rollout_scaled_train.nex',0,211,2,1000,4,50,1)
            scaled=(d/'scaled-rollout-attention.json').read_bytes();sc=json.loads(scaled)
            shraw=(d/'attention-scaled-rollout-training.json').read_bytes();sh=json.loads(shraw)['loss']
            assert sc['base']==ck['base'] and sc['mode']==ck['mode'] and sc['attention']==ck['attention']
            assert len(sh)==5 and sh[-1][0]<sh[0][0] and all(b[0]<=a[0] for a,b in zip(sh,sh[1:]))
            near(sh[0],hist[0]);near(sh[-1],loss(sc,rows,2,1))
            assert max(abs(a-b) for a,b in zip(sc['weights'],ck['weights']))<=.200000000001
            assert base.read_bytes()==raw and fit.read_bytes()==trained
            ho.write_text(json.dumps(held));call(route,'creator_attention_rollout_eval.nex',0,9182,2,1000)
            eraw=ev.read_bytes();e=json.loads(eraw);test=bank(ck,held,9182,2)
            near(e['before'],loss(ck,test,2,1));near(e['after'],loss(t,test,2,1))
            # Both continuous objective and separately quantized generation on untouched motion conditions.
            tr.unlink();ho.unlink();pol.unlink();scores=[]
            for i in range(confirm['clips']):
                cond=confirm['conditions_q1000'][2*i:2*i+2];target=confirm['rgb8'][i*144:(i+1)*144]
                for seed in (123,124):
                    pair=[]
                    for model,content in ((ck,raw),(t,trained),(sc,scaled)):
                        base.write_bytes(content)
                        call(route,'creator_residual_attention_generate.nex',0,seed,3,4,4,*cond,2,0,1000)
                        lat,pixels=sample(model,3,4,4,cond,seed,2,0,1)
                        got=json.loads((d/'attention-sample.json').read_bytes());near(got,lat)
                        rgb=b''.join(read(d/f'attention-frame-{f}.png',4,4) for f in range(3))
                        assert all(abs(x-y)<=1 for x,y in zip(rgb,pixels))
                        pair.append(pixel_metrics(rgb,target,3,4,4))
                    scores.append([seed,cond,*pair])
            base.write_bytes(raw);assert fit.read_bytes()==trained
            scaled_held=loss(sc,test,2,1)
            routes.append((raw,trained,rraw,eraw,scaled,shraw,scores))
            print(route,'rollout training',hist[0],hist[-1],'held',e,'scaled train',sh[-1],'scaled held',scaled_held,'motion confirmation RGB/change SSE before/raw/scaled',scores,flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS decoded rollout: full-trajectory derivatives, frozen parent, held moving-object evaluation and paired confirmation')
if __name__=='__main__':main()
