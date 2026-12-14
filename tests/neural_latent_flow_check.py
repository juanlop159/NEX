"""Train in NEX, check gradients, held losses and generation against independent reference."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_latent_fixture import fixture,patch
from neural_latent_oracle import init,next_seed,codec_loss,bank,prior_loss,sample

def close(a,b,eps=1e-9):assert abs(a-b)<=eps,(a,b)
def sequence(a,b,eps=1e-9):
    assert len(a)==len(b)
    for x,y in zip(a,b):close(x,y,eps)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);train,held,p=fixture();h,z,ph=p['hidden'],p['latent'],p['prior_hidden'];s=p['seed']
    initial=dict(schema='nex-latent-flow/1',hidden=h,latent=z,prior_hidden=ph,encoder=init(12,h,z,s),decoder=init(z,h,12,next_seed(s)),prior=init(z+6,ph,z,next_seed(next_seed(s))))
    route_outputs=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);tr=d/'latent-training.json';policy=d/'latent-training-policy.json';hold=d/'latent-heldout.json'
        model=d/'latent-flow.json';report=d/'latent-training-report.json';evaluation=d/'latent-heldout-report.json';samplefile=d/'latent-sample.json'
        tr.write_text(json.dumps(train));policy.write_text(json.dumps(p))
        def invoke(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            for file in (model,report,evaluation,samplefile,hold,*d.glob('latent-frame-*.png')):file.unlink(missing_ok=True)
            tr.write_text(json.dumps(train));policy.write_text(json.dumps(p))
            # Explicit finite differences, including temporal loss on both codec halves.
            q=invoke(route,'creator_latent_flow_gradient.nex');g=json.loads(q.stdout)
            assert g['schema']=='nex-latent-gradients/1'
            rows=bank(initial,train,next_seed(s),p['noise_repeats'])
            objective=lambda:codec_loss(initial,train,p['temporal_q1000']/1000)[0]
            close(g['codec_loss'],objective());close(g['prior_loss'],prior_loss(initial,rows))
            for key in ('encoder','decoder','prior'):
                w=initial[key];assert len(g[key])==len(w)
                loss=(lambda:prior_loss(initial,rows)) if key=='prior' else objective
                for i in sorted(set([0,1,len(w)//4,len(w)//2,3*len(w)//4,len(w)-1])):
                    old=w[i];eps=1e-5;w[i]=old+eps;plus=loss();w[i]=old-eps;minus=loss();w[i]=old
                    close(g[key][i],(plus-minus)/(2*eps),2e-7)
            # No held targets present while training.
            invoke(route,'creator_latent_flow_train.nex',0)
            raw=model.read_bytes();training=report.read_bytes();ck=json.loads(raw);r=json.loads(training)
            assert ck['schema']=='nex-latent-flow/1'
            for k in ('hidden','latent','prior_hidden'):assert ck[k]==initial[k]
            for k in ('encoder','decoder','prior'):assert len(ck[k])==len(initial[k]) and ck[k]!=initial[k]
            for key,steps in (('codec_loss',p['codec_steps']),('prior_loss',p['prior_steps'])):
                hist=r[key];assert len(hist)==steps+1 and hist[-1]<hist[0]
                assert all(b<=a for a,b in zip(hist,hist[1:])),key
            close(r['codec_loss'][0],objective());close(r['codec_loss'][-1],codec_loss(ck,train,p['temporal_q1000']/1000)[0])
            frozen_bank=bank(ck,train,next_seed(s),p['noise_repeats'])
            close(r['prior_loss'][0],prior_loss(dict(ck,prior=initial['prior']),frozen_bank))
            close(r['prior_loss'][-1],prior_loss(ck,frozen_bank))
            hold.write_text(json.dumps(held))
            invoke(route,'creator_latent_flow_eval.nex',-1,9182);assert not evaluation.exists()
            invoke(route,'creator_latent_flow_eval.nex',0,9182);eraw=evaluation.read_bytes();e=json.loads(eraw)
            _,mse,change=codec_loss(ck,held,1);v=prior_loss(ck,bank(ck,held,9182,2))
            close(e['reconstruction_mse'],mse);close(e['change_mse'],change);close(e['velocity_mse'],v)
            assert mse<codec_loss(initial,held,1)[1]
            # Compare prior on a fixed trained codec, not across different latent coordinates.
            before_prior=prior_loss(dict(ck,prior=initial['prior']),bank(ck,held,9182,2))
            assert v<before_prior,(v,before_prior)
            # Generation with only weights and args: remove training and held datasets.
            tr.unlink();hold.unlink();policy.unlink()
            def generate(seed,frames,conditions,method):
                args=(seed,frames,4,4,*conditions,4,method)
                for path in (samplefile,*d.glob('latent-frame-*.png')):path.unlink(missing_ok=True)
                invoke(route,'creator_latent_flow_generate.nex',-1,*args)
                assert not samplefile.exists() and not list(d.glob('latent-frame-*.png'))
                invoke(route,'creator_latent_flow_generate.nex',0,*args)
                lat,expected=sample(ck,frames,4,4,conditions,seed,4,method)
                sequence(json.loads(samplefile.read_bytes()),lat)
                actual=b''.join(read(d/f'latent-frame-{i}.png',4,4) for i in range(frames))
                assert len(actual)==len(expected) and all(abs(x-y)<=1 for x,y in zip(actual,expected))
                assert model.read_bytes()==raw
                return (samplefile.read_bytes(),tuple((d/f'latent-frame-{i}.png').read_bytes() for i in range(frames)),actual)
            first=generate(123,2,[0,0],1);assert first==generate(123,2,[0,0],1)
            assert generate(124,2,[0,0],1)[0]!=first[0]
            assert generate(123,2,[1000,-1000],1)[0]!=first[0]
            assert generate(123,2,[0,0],0)[0]!=first[0]
            still=generate(123,1,[0,0],1)
            # Malformed checkpoint must refuse and preserve previous valid outputs.
            bad=dict(ck,decoder=ck['decoder'][:-1]);model.write_text(json.dumps(bad))
            q=run(exe,route,'creator_latent_flow_generate.nex',d,0,123,1,4,4,0,0,4,1)
            assert q.returncode!=0 and samplefile.read_bytes()==still[0] and (d/'latent-frame-0.png').read_bytes()==still[1][0]
            model.write_bytes(raw)
            route_outputs.append((raw,training,eraw,first[:2],still[:2]))
            print(route,'codec train',r['codec_loss'][0],r['codec_loss'][-1],'prior train',r['prior_loss'][0],r['prior_loss'][-1],
                  'held RGB MSE',codec_loss(initial,held,1)[1],mse,'held velocity MSE',before_prior,v,'held change',change,flush=True)
        if not a.route:assert route_outputs[0]==route_outputs[1]
    print('PASS learned latent flow: finite-difference gradients, held losses, seed/condition/no-data generation, exact route artifacts')
if __name__=='__main__':main()
