"""Train each matched attention control, verify held loss and sample parity; no superiority assertion."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_latent_fixture import fixture,clips
from neural_latent_joint_oracle import pixel_metrics
from neural_residual_attention_oracle import bank,losses,sample,init
from neural_latent_oracle import next_seed

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held,p=fixture();n=8;per=4;head=4;seed=73;repeats=2;steps=16
    routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);tr=d/'latent-training.json';hold=d/'latent-heldout.json';policy=d/'latent-training-policy.json'
        basepath=d/'latent-flow.json';ckpath=d/'residual-attention.json';rep=d/'residual-attention-training.json';ev=d/'residual-attention-heldout.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        def generate(route,ck,s,cond,gain,frames=2):
            call(route,'creator_residual_attention_generate.nex',0,s,frames,4,4,*cond,4,1,gain)
            raw=(d/'attention-sample.json').read_bytes()
            files=tuple((d/f'attention-frame-{f}.png').read_bytes() for f in range(frames))
            rgb=b''.join(read(d/f'attention-frame-{f}.png',4,4) for f in range(frames))
            lat,pixels=sample(ck,frames,4,4,cond,s,4,1,gain/1000)
            got=json.loads(raw);assert len(got)==len(lat) and all(abs(x-y)<1e-9 for x,y in zip(got,lat))
            assert all(abs(x-y)<=1 for x,y in zip(rgb,pixels))
            return raw,files,rgb
        for route in ((a.route,) if a.route else ('run','interpret')):
            tr.write_text(json.dumps(train));policy.write_text(json.dumps(p));hold.unlink(missing_ok=True)
            call(route,'creator_latent_flow_train.nex',0);base_raw=basepath.read_bytes();base=json.loads(base_raw)
            rows=bank(base,train,next_seed(seed),repeats);test=bank(base,held,9182,2);results=[]
            for mode in range(1,6):
                tr.write_text(json.dumps(train));hold.unlink(missing_ok=True)
                call(route,'creator_residual_attention_train.nex',0,seed,head,mode,steps,500,repeats)
                raw=ckpath.read_bytes();rraw=rep.read_bytes();ck=json.loads(raw);hist=json.loads(rraw)['loss']
                assert ck['schema']=='nex-residual-attention-flow/1' and ck['base']==base and ck['mode']==mode and ck['attention']==head
                assert basepath.read_bytes()==base_raw and len(hist)==steps+1 and hist[-1]<hist[0]
                assert all(b<=a for a,b in zip(hist,hist[1:]))
                a0,a1=losses(ck,rows,n,per);assert abs(hist[0]-a0)<1e-9 and abs(hist[-1]-a1)<1e-9
                initial=init(base['latent']+6,head,base['latent'],seed)
                if mode<=2:assert ck['weights'][:2*head*(base['latent']+6)]==initial[:2*head*(base['latent']+6)]
                else:assert ck['weights'][:2*head*(base['latent']+6)]!=initial[:2*head*(base['latent']+6)]
                hold.write_text(json.dumps(held));call(route,'creator_residual_attention_eval.nex',0,9182);eraw=ev.read_bytes();e=json.loads(eraw)
                b0,b1=losses(ck,test,n,per)
                assert abs(e['base_mse']-b0)<1e-9 and abs(e['attention_mse']-b1)<1e-9
                # No train/held data read during generation.
                tr.unlink();hold.unlink()
                scores=[]
                for s,cond in ((123,[0,0]),(124,[500,-500])):
                    off=generate(route,ck,s,cond,0)
                    call(route,'creator_latent_flow_generate.nex',0,s,2,4,4,*cond,4,1)
                    assert off[0]==(d/'latent-sample.json').read_bytes()
                    assert off[1]==tuple((d/f'latent-frame-{f}.png').read_bytes() for f in range(2))
                    on=generate(route,ck,s,cond,1000)
                    assert on==generate(route,ck,s,cond,1000)
                    truth=clips([tuple(x/1000 for x in cond)])['rgb8']
                    scores.append([s,cond,pixel_metrics(off[2],truth,2,4,4),pixel_metrics(on[2],truth,2,4,4)])
                still=generate(route,ck,123,[0,0],1000,1);assert len(still[2])==48
                bad=dict(ck,weights=ck['weights'][:-1]);ckpath.write_text(json.dumps(bad))
                q=run(exe,route,'creator_residual_attention_generate.nex',d,0,123,1,4,4,0,0,4,1,1000)
                assert q.returncode!=0 and (d/'attention-sample.json').read_bytes()==still[0]
                ckpath.write_bytes(raw);results.append((raw,rraw,eraw,scores,still[:2]))
                print(route,'mode',mode,'train',a0,a1,'held',b0,b1,'generation RGB/change pairs',scores,flush=True)
            routes.append((base_raw,results))
        if not a.route:assert routes[0]==routes[1]
    print('PASS residual attention: five matched controls, frozen base, zero-gain exact parity, held losses and paired generation')
if __name__=='__main__':main()
