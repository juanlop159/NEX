"""Verify exact Heun adjoint, spatial detail loss, guard and held motion confirmation."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_latent_fixture import fixture
from neural_motion_fixture import splits
from neural_heun_detail_oracle import bank,loss,metrics
from neural_attention_rollout_oracle import loss as old_loss
from neural_residual_attention_oracle import sample

def near(a,b,eps=1e-9):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b)),(a,b)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held,confirm=splits();_,_,p=fixture()
    p=dict(p,codec_steps=16,prior_steps=20,noise_repeats=1);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);tr=d/'latent-training.json';ho=d/'latent-heldout.json';pol=d/'latent-training-policy.json'
        base=d/'residual-attention.json';fit=d/'heun-detail-attention.json';rep=d/'heun-detail-training.json';ev=d/'heun-detail-heldout.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            tr.write_text(json.dumps(train));pol.write_text(json.dumps(p));ho.unlink(missing_ok=True)
            call(route,'creator_latent_flow_train.nex',0)
            call(route,'creator_residual_attention_train.nex',0,73,4,3,8,500,1)
            raw=base.read_bytes();ck=json.loads(raw);rows=bank(ck,train,211,1)
            maxerr=0.
            for method,spatial in ((0,0),(0,.75),(1,.75)):
                q=call(route,'creator_heun_detail_gradient.nex',211,2,method,round(1000*spatial),1000);g=json.loads(q.stdout)
                assert g['schema']=='nex-heun-detail-gradient/1'
                near(g['metrics'],loss(ck,rows,2,method,spatial,1))
                if method==0 and spatial==0:near([g['metrics'][i] for i in (0,1,3)],old_loss(ck,rows,2,1))
                w=ck['weights'];head=ck['attention'];block=head*(ck['base']['latent']+6)
                assert len(g['grad'])==len(w)
                for i in (0,block-1,block,2*block-1,2*block,3*block-1,3*block,len(w)-1):
                    old=w[i];eps=1e-5;w[i]=old+eps;plus=loss(ck,rows,2,method,spatial,1)[0]
                    w[i]=old-eps;minus=loss(ck,rows,2,method,spatial,1)[0];w[i]=old
                    err=abs(g['grad'][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err);assert err<2e-7,(method,i,err)
            args=(211,2,1,750,1000,3,50,1)
            fit.unlink(missing_ok=True);rep.unlink(missing_ok=True)
            call(route,'creator_heun_detail_train.nex',-1,*args,0,0)
            assert not fit.exists() and not rep.exists()
            call(route,'creator_heun_detail_train.nex',0,*args,0,0)
            trained=fit.read_bytes();t=json.loads(trained);rraw=rep.read_bytes();r=json.loads(rraw);hist=r['metrics']
            assert t['base']==ck['base'] and t['mode']==ck['mode'] and t['attention']==ck['attention'] and base.read_bytes()==raw
            assert len(hist)==4 and hist[-1][0]<hist[0][0] and all(b[0]<=a[0] for a,b in zip(hist,hist[1:]))
            assert len(r['accepted_rate'])==3 and all(0<=x<=.05 for x in r['accepted_rate'])
            near(hist[0],loss(ck,rows,2,1,.75,1));near(hist[-1],loss(t,rows,2,1,.75,1))
            call(route,'creator_heun_detail_train.nex',0,*args,1,0)
            guarded=fit.read_bytes();gc=json.loads(guarded);graw=rep.read_bytes();gr=json.loads(graw);gh=gr['metrics']
            assert gc['base']==ck['base'] and base.read_bytes()==raw
            near(gh[0],hist[0]);near(gh[-1],loss(gc,rows,2,1,.75,1))
            assert all(all(v<=u for u,v in zip(a,b)) for a,b in zip(gh,gh[1:]))
            assert all(0<=x<=.05 for x in gr['accepted_rate'])
            for bad in ((211,0,1,750,1000,3,50,1,1,0),(211,2,2,750,1000,3,50,1,1,0)):
                q=run(exe,route,'creator_heun_detail_train.nex',d,0,*bad)
                assert q.returncode!=0 and fit.read_bytes()==guarded and rep.read_bytes()==graw
            fit.write_bytes(trained);rep.write_bytes(rraw)
            ho.write_text(json.dumps(held));call(route,'creator_heun_detail_eval.nex',0,9182,2,1,750,1000)
            eraw=ev.read_bytes();e=json.loads(eraw);test=bank(ck,held,9182,2)
            near(e['before'],loss(ck,test,2,1,.75,1));near(e['after'],loss(t,test,2,1,.75,1));near(e['no_attention'],loss(ck,test,2,1,.75,1,0))
            # No target or dataset available to the generator.
            tr.unlink();ho.unlink();pol.unlink();scores=[]
            for i in range(confirm['clips']):
                cond=confirm['conditions_q1000'][2*i:2*i+2];target=confirm['rgb8'][i*144:(i+1)*144]
                for seed in (123,124):
                    pair=[]
                    for model,content,gain in ((ck,raw,0),(ck,raw,1),(t,trained,1),(gc,guarded,1)):
                        base.write_bytes(content)
                        call(route,'creator_residual_attention_generate.nex',0,seed,3,4,4,*cond,2,1,1000*gain)
                        lat,pixels=sample(model,3,4,4,cond,seed,2,1,gain)
                        near(json.loads((d/'attention-sample.json').read_bytes()),lat)
                        rgb=b''.join(read(d/f'attention-frame-{f}.png',4,4) for f in range(3))
                        assert all(abs(x-y)<=1 for x,y in zip(rgb,pixels))
                        pair.append(metrics(list(rgb),target,3,4,4,.75,1))
                    scores.append([seed,cond,*pair])
            base.write_bytes(raw);assert fit.read_bytes()==trained
            routes.append((raw,trained,rraw,guarded,graw,eraw,scores))
            print(route,'max finite difference',maxerr,'train',hist[0],hist[-1],'guard',gh[-1],
                  'held',e,'guarded held',loss(gc,test,2,1,.75,1),'confirmation noatt/base/detail/guard',scores,flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS exact Heun detail trajectory: gradients, patch edges, guard, frozen base and paired motion confirmation')
if __name__=='__main__':main()
