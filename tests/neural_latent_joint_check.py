"""Train joint video flow on a frozen codec; measure held velocity and matched seed generation."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_latent_fixture import fixture,clips
from neural_latent_oracle import init,next_seed,sample
from neural_latent_joint_oracle import joint_bank,joint_loss,joint_sample,pixel_metrics

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held,p=fixture();routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);tr=d/'latent-training.json';policy=d/'latent-training-policy.json';hold=d/'latent-heldout.json'
        model=d/'latent-flow.json';joint=d/'joint-latent-flow.json';report=d/'joint-latent-training-report.json';ev=d/'joint-latent-heldout-report.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            for path in (hold,model,joint,report,ev):path.unlink(missing_ok=True)
            tr.write_text(json.dumps(train));policy.write_text(json.dumps(p))
            call(route,'creator_latent_flow_train.nex',0);base_raw=model.read_bytes();base=json.loads(base_raw)
            call(route,'creator_latent_joint_train.nex',0,73,16,48,500,3)
            raw=joint.read_bytes();ck=json.loads(raw);r=json.loads(report.read_bytes());hist=r['loss']
            assert ck['schema']=='nex-joint-latent-flow/1' and ck['frames']==train['frames']
            assert ck['encoder']==base['encoder'] and ck['decoder']==base['decoder'] and model.read_bytes()==base_raw
            assert len(hist)==49 and hist[-1]<hist[0] and all(b<=a for a,b in zip(hist,hist[1:]))
            n=ck['frames']*ck['latent'];initial=dict(ck,prior=init(n+5,ck['prior_hidden'],n,73))
            bank=joint_bank(ck,train,next_seed(73),3)
            assert abs(hist[0]-joint_loss(initial,bank))<1e-9 and abs(hist[-1]-joint_loss(ck,bank))<1e-9
            hold.write_text(json.dumps(held));call(route,'creator_latent_joint_eval.nex',0,9182);eraw=ev.read_bytes()
            test=joint_bank(ck,held,9182,2);before=joint_loss(initial,test);after=joint_loss(ck,test)
            assert abs(json.loads(eraw)['velocity_mse']-after)<1e-9 and after<before
            tr.unlink();policy.unlink();hold.unlink()
            def generate(seed,cond,method):
                call(route,'creator_latent_joint_generate.nex',0,seed,4,4,*cond,4,method)
                lat,rgb=joint_sample(ck,4,4,cond,seed,4,method)
                lr=(d/'joint-latent-sample.json').read_bytes();actual=json.loads(lr)
                assert len(lat)==len(actual) and all(abs(x-y)<1e-9 for x,y in zip(lat,actual))
                files=tuple((d/f'joint-latent-frame-{f}.png').read_bytes() for f in range(ck['frames']))
                pixels=b''.join(read(d/f'joint-latent-frame-{f}.png',4,4) for f in range(ck['frames']))
                assert len(pixels)==len(rgb) and all(abs(x-y)<=1 for x,y in zip(pixels,rgb))
                assert joint.read_bytes()==raw and model.read_bytes()==base_raw
                return lr,files,pixels
            first=generate(123,[0,0],1);assert first==generate(123,[0,0],1)
            assert generate(124,[0,0],1)[0]!=first[0];assert generate(123,[1000,-1000],1)[0]!=first[0]
            assert generate(123,[0,0],0)[0]!=first[0]
            # Same frame-major initial noise, condition and sampler. No assumption of superiority.
            scores=[]
            for seed in (123,124,125):
                for cond in ([0,0],[500,-500]):
                    j=generate(seed,cond,1)[2]
                    call(route,'creator_latent_flow_generate.nex',0,seed,2,4,4,*cond,4,1)
                    pimg=b''.join(read(d/f'latent-frame-{f}.png',4,4) for f in range(2))
                    truth=clips([tuple(c/1000 for c in cond)])['rgb8']
                    scores.append([seed,cond,pixel_metrics(pimg,truth,2,4,4),pixel_metrics(j,truth,2,4,4)])
            stable=generate(123,[0,0],1)
            joint.write_text(json.dumps(dict(ck,frames=3)))
            q=run(exe,route,'creator_latent_joint_generate.nex',d,0,123,4,4,0,0,4,1);assert q.returncode!=0
            assert (d/'joint-latent-sample.json').read_bytes()==stable[0]
            joint.write_bytes(raw);routes.append((raw,report.read_bytes(),eraw,first[:2],scores))
            print(route,'joint train',hist[0],hist[-1],'held',before,after,'paired generated RGB/change SSE',scores,flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS joint latent flow: frozen codec, whole-clip velocity, same-seed RGB/change comparison, no data at inference')
if __name__=='__main__':main()
