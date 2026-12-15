"""Paired RGB training with actual synthetic CLIP contexts and independent trajectory gradients."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from clip_text_check import fixture,reference
from neural_caption_adapter_oracle import unit
from neural_latent_fixture import clips
from neural_latent_oracle import init as mlp_init
from neural_residual_attention_quality_check import checkpoint
from neural_factorized_oracle import init,offsets,sample
from neural_paired_trajectory_oracle import bank,loss,guard,evaluate

def near(a,b,eps=1e-8):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if isinstance(x,list):near(x,y,eps)
        else:assert abs(x-y)<eps,(x,y)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];encoder,p,_,_=fixture()
    vocab={c+'</w>':i for i,c in enumerate('abcdefghi')};vocab.update({'<|startoftext|>':9,'<|endoftext|>':10})
    cfg=[11,5,2,2,7,2,3];visual=checkpoint();visual['mode']=5
    visual['base']['prior']=mlp_init(8,2,2,51)
    visual['base']['decoder']=mlp_init(2,2,12,61)
    c=[8,4,2,2,2,1,1,3];w=init(c,73);w[-4:]=[.08,-.12,.15,.1]
    def context(s):
        ids=[9,*[ord(c)-97 for c in s.split()],10];x=reference(p,ids)
        return [v for i in range(0,len(x),4) for v in unit(x[i:i+4])]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);enc=d/'caption-encoder.safetensors';voc=d/'caption-vocab.json';mer=d/'caption-merges.txt'
        enc.write_bytes(encoder);voc.write_text(json.dumps(vocab));mer.write_text('#version: 0.2\n')
        (d/'caption-encoder.json').write_text(json.dumps(dict(schema='nex-caption-encoder/1',id='synthetic-paired-v1',cfg=cfg,merge_count=0)))
        meta=dict(id='synthetic-paired-v1',cfg=cfg,merge_count=0,sizes=[enc.stat().st_size,voc.stat().st_size,mer.stat().st_size])
        ck=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=w)
        def data(texts,conditions):
            j=clips(conditions,frames=2,w=4,h=2);j.pop('conditions_q1000')
            j.update(schema='nex-token-clips/1',encoder=meta,contexts=[context(s) for s in texts]);return j
        train=data(['a','b c'],[(-1,-1),(1,1)])
        held=data(['a b','b a'],[(-.5,.5),(.5,-.5)])
        confirmation=data(['c d','e'],[(-.75,.25),(.25,-.75)])
        for j in (train,held,confirmation):assert j['contexts'][0]!=j['contexts'][1]
        model=d/'factorized-flow.json';model.write_text(json.dumps(ck));raw=model.read_bytes()
        tr=d/'token-training.json';ho=d/'token-heldout.json';co=d/'token-confirmation.json'
        fit=d/'paired-factorized-flow.json';rep=d/'paired-trajectory-training.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            model.write_bytes(raw);tr.write_text(json.dumps(train));ho.unlink(missing_ok=True);co.unlink(missing_ok=True)
            rows=bank(ck,train,211,1);maxerr=0.
            for method,pair in ((0,0),(1,.5)):
                q=json.loads(call(route,'creator_paired_trajectory_gradient.nex',211,2,method,750,1000,int(1000*pair)).stdout)
                args=(2,method,.75,1,pair)
                near(q['metrics'],loss(ck,rows,*args)[0]);assert len(q['grad'])==len(w)
                indices={0,7,len(w)-1,len(w)-4}
                for l,k,off in offsets(c):indices.update((off,off+c[3],off+2*c[3],off+3*c[3]))
                for i in sorted(indices):
                    old=w[i];eps=1e-5;w[i]=old+eps;plus=loss(ck,rows,*args)[0][0]
                    w[i]=old-eps;minus=loss(ck,rows,*args)[0][0];w[i]=old
                    err=abs(q['grad'][i]-(plus-minus)/(2*eps));maxerr=max(maxerr,err);assert err<2e-7,(method,i,err)
            args=(211,1,1,750,1000,500,1,25,1)
            fit.unlink(missing_ok=True);rep.unlink(missing_ok=True)
            call(route,'creator_paired_trajectory_train.nex',-1,*args,0,0);assert not fit.exists() and not rep.exists()
            call(route,'creator_paired_trajectory_train.nex',0,*args,0,0)
            trained=fit.read_bytes();rraw=rep.read_bytes();t=json.loads(trained);hist=json.loads(rraw)['metrics']
            assert t['base']==visual and t['encoder']==meta and t['config']==c and model.read_bytes()==raw
            assert hist[1][0]<hist[0][0] and len(hist)==2
            near(hist[0],loss(ck,rows,1,1,.75,1,.5)[0]);near(hist[1],loss(t,rows,1,1,.75,1,.5)[0])
            call(route,'creator_paired_trajectory_train.nex',0,*args,1,0)
            guarded=fit.read_bytes();graw=rep.read_bytes();g=json.loads(guarded);gh=json.loads(graw)['metrics']
            near(gh[1],loss(g,rows,1,1,.75,1,.5)[0])
            before=loss(ck,rows,1,1,.75,1,.5)[1];after=loss(g,rows,1,1,.75,1,.5)[1]
            # Tolerate only arithmetic roundoff in independent oracle comparison, not NEX guard.
            assert guard(before,after,1e-10)
            assert gh[1][0]<=gh[0][0]
            fit.write_bytes(trained);rep.write_bytes(rraw);ho.write_text(json.dumps(held));co.write_text(json.dumps(confirmation))
            ev=[]
            for split,ds,seed in ((1,held,9182),(2,confirmation,311)):
                path=d/('paired-trajectory-heldout.json' if split==1 else 'paired-trajectory-confirmation.json')
                call(route,'creator_paired_trajectory_eval.nex',0,split,seed,1,1,750,1000,500)
                out=path.read_bytes();r=json.loads(out);want=evaluate(ck,t,bank(ck,ds,seed,2),1,1,.75,1,.5)
                for key in ('neutral','before','after','swapped'):near(r[key],want[key])
                assert r['guard_pass']==want['guard_pass']
                ev.append(out);print(route,'split',split,'paired decoded metrics',r,flush=True)
            # Duplicate contexts are not valid semantic pairs, must preserve previous outputs.
            bad=dict(held,contexts=[held['contexts'][0]]*2);ho.write_text(json.dumps(bad))
            q=run(exe,route,'creator_paired_trajectory_eval.nex',d,0,1,9182,1,1,750,1000,500)
            assert q.returncode!=0 and (d/'paired-trajectory-heldout.json').read_bytes()==ev[0]
            tr.unlink();ho.unlink();co.unlink()
            model.write_bytes(trained);(d/'caption-prompt.txt').write_text('a b')
            call(route,'creator_factorized_cached_generate.nex',0,123,2,4,2,1,1,1000)
            expected,rgb=sample(t,context('a b'),2,4,2,123,1,1,1)
            sraw=(d/'cached-factorized-sample.json').read_bytes();near(json.loads(sraw),expected)
            pngs=tuple((d/f'cached-factorized-frame-{i}.png').read_bytes() for i in range(2))
            actual=b''.join(read(d/f'cached-factorized-frame-{i}.png',4,2) for i in range(2))
            assert len(actual)==len(rgb) and all(abs(a-b)<=1 for a,b in zip(actual,rgb))
            assert fit.read_bytes()==trained and enc.read_bytes()==encoder
            model.write_bytes(raw);routes.append((trained,rraw,guarded,graw,ev,sraw,pngs))
            print(route,'max finite difference',maxerr,'train',hist,'guard',gh,flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS paired full Transformer trajectory: exact gradient, guarded update, held controls and no-data inference')
if __name__=='__main__':main()
