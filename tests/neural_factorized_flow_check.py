"""Small end-to-end factorized stack: paired RGB training and untouched prompt inference."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from clip_text_check import fixture,reference
from neural_caption_adapter_oracle import unit
from neural_motion_fixture import moving_clips
from neural_residual_attention_quality_check import checkpoint
from neural_latent_oracle import init as mlp_init
from neural_factorized_oracle import init,bank,loss,evaluate,sample,scores
from neural_token_cross_oracle import evaluate as single_eval,scores as single_scores

def near(a,b,eps=1e-8):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if isinstance(x,list):near(x,y,eps)
        else:assert abs(x-y)<eps,(x,y)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];weights,p,_,_=fixture()
    vocab={c+'</w>':i for i,c in enumerate('abcdefghi')};vocab.update({'<|startoftext|>':9,'<|endoftext|>':10})
    cfg=[11,5,2,2,7,2,3];visual=checkpoint();visual['mode']=5;visual['base']['encoder']=mlp_init(12,2,2,91)
    def ids(s):return [9,*[ord(c)-97 for c in s.lower().split()],10]
    def context(s):
        x=reference(p,ids(s));return [v for i in range(0,len(x),4) for v in unit(x[i:i+4])]
    def clips(texts,conditions):
        j=moving_clips(conditions,frames=2,w=4,h=4);j.pop('conditions_q1000');j['schema']='nex-caption-clips/1';j['captions']=texts;return j
    train=clips(['a','b c'],[(-1,-1),(1,1)])
    held=clips(['a b','b a'],[(-.5,.5),(.5,-.5)])
    confirm=clips(['c d','e'],[(-.75,.25),(.25,-.75)])
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);enc=d/'caption-encoder.safetensors';voc=d/'caption-vocab.json';mer=d/'caption-merges.txt'
        enc.write_bytes(weights);voc.write_text(json.dumps(vocab));mer.write_text('#version: 0.2\n')
        (d/'caption-encoder.json').write_text(json.dumps(dict(schema='nex-caption-encoder/1',id='synthetic-factorized-v1',cfg=cfg,merge_count=0)))
        meta=dict(id='synthetic-factorized-v1',cfg=cfg,merge_count=0,sizes=[enc.stat().st_size,voc.stat().st_size,mer.stat().st_size])
        base=d/'stream-attention.json';base.write_text(json.dumps(visual));frozen=base.read_bytes()
        model=d/'factorized-flow.json';report=d/'factorized-training.json';prompt=d/'caption-prompt.txt';lat=d/'factorized-sample.json';gen=d/'factorized-generation.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        def extract(route,split,j):
            name=('training','heldout','confirmation')[split];path=d/f'token-{name}-captions.json';dest=d/f'token-{name}.json'
            path.write_text(json.dumps(j));call(route,'creator_token_context_extract.nex',0,split)
            got=json.loads(dest.read_bytes());assert got['encoder']==meta
            near(got['contexts'],[context(s) for s in j['captions']]);return got
        for route in ((a.route,) if a.route else ('run','interpret')):
            base.write_bytes(frozen);model.unlink(missing_ok=True);report.unlink(missing_ok=True)
            for name in ('token-heldout.json','token-confirmation.json'):(d/name).unlink(missing_ok=True)
            data=extract(route,0,train);args=(73,2,2,2,2,3,2,50,1)
            call(route,'creator_factorized_train.nex',-1,*args);assert not model.exists() and not report.exists()
            call(route,'creator_factorized_train.nex',0,*args)
            raw=model.read_bytes();rr=report.read_bytes();ck=json.loads(raw);r=json.loads(rr);hist=r['loss']
            assert ck['base']==visual and ck['encoder']==meta and ck['config']==[8,4,2,2,2,2,2,3]
            initial=dict(ck,weights=init(ck['config'],73));b=bank(ck,data,73,1)
            near([hist[0],hist[-1]],[loss(initial,b,4)[1],loss(ck,b,4)[1]])
            assert len(hist)==3 and hist[-1]<hist[0] and all(y<=x for x,y in zip(hist,hist[1:]))
            assert len(r['accepted_rate'])==2 and all(0<=v<=.05 for v in r['accepted_rate'])
            assert base.read_bytes()==frozen
            # Same frozen visual parent, dataset, seed, updates, rate and noise repeats.
            # Parameter counts and per-update compute differ; this is not compute-matched.
            singlepath=d/'token-cross-flow.json'
            call(route,'creator_token_cross_train.nex',0,73,2,1,2,50,1)
            single_raw=singlepath.read_bytes();single=json.loads(single_raw)
            assert single['base']==visual and single['encoder']==meta
            h=extract(route,1,held);c=extract(route,2,confirm)
            call(route,'creator_factorized_eval.nex',0,1,9182);eraw=(d/'factorized-heldout.json').read_bytes()
            near(json.loads(eraw)['velocity_mse'],evaluate(ck,h,9182))
            call(route,'creator_factorized_eval.nex',0,2,311);craw=(d/'factorized-confirmation.json').read_bytes()
            near(json.loads(craw)['velocity_mse'],evaluate(ck,c,311))
            call(route,'creator_factorized_score.nex',0,1,1,123,124);sraw=(d/'factorized-score.json').read_bytes()
            near(json.loads(sraw)['rows'],scores(ck,c,(123,124),1,1))
            call(route,'creator_factorized_compare.nex',0,311,1,1,123,124)
            comparison=(d/'factorized-comparison.json').read_bytes();cmp=json.loads(comparison)
            sv=single_eval(single,c,311);fv=evaluate(ck,c,311)
            near(cmp['velocity_mse'],[fv[0],sv[1],sv[2],fv[1],fv[2],sv[3]])
            assert cmp['trainable_parameters']==[len(single['weights']),len(ck['weights'])]
            sr=single_scores(single,c,(123,124),1,1);fr=scores(ck,c,(123,124),1,1)
            near(cmp['rows'],[a[:7]+b[7:]+a[7:] for a,b in zip(fr,sr)])
            assert singlepath.read_bytes()==single_raw and model.read_bytes()==raw
            print(route,'matched single vs stack comparison',cmp,flush=True)
            print(route,'train',hist,'held neutral/matched/swapped',json.loads(eraw),'confirmation',json.loads(sraw),flush=True)
            for pth in (*d.glob('token-*-captions.json'),*(d/n for n in ('token-training.json','token-heldout.json','token-confirmation.json'))):pth.unlink()
            base.unlink();outputs=[]
            for text in ('a b','b a'):
                prompt.write_text(text)
                for gain in (0,1000):
                    args=(123,2,4,4,1,1,gain)
                    gen.unlink(missing_ok=True);lat.unlink(missing_ok=True)
                    for pth in d.glob('factorized-frame-*.png'):pth.unlink()
                    call(route,'creator_factorized_generate.nex',-1,*args);assert not gen.exists() and not lat.exists() and not list(d.glob('factorized-frame-*.png'))
                    call(route,'creator_factorized_generate.nex',0,*args);gr=gen.read_bytes();s=lat.read_bytes()
                    assert json.loads(gr)['ids']==ids(text)
                    expected,rgb=sample(ck,context(text),2,4,4,123,1,1,gain/1000);near(json.loads(s),expected)
                    pngs=tuple((d/f'factorized-frame-{f}.png').read_bytes() for f in range(2))
                    actual=b''.join(read(d/f'factorized-frame-{f}.png',4,4) for f in range(2))
                    assert len(actual)==len(rgb) and all(abs(a-b)<=1 for a,b in zip(actual,rgb))
                    call(route,'creator_factorized_generate.nex',0,*args);assert lat.read_bytes()==s and gen.read_bytes()==gr
                    outputs.append((gr,s,pngs))
            assert outputs[0][1:]==outputs[2][1:]
            # Context sensitivity is measured, not assumed to mean prompt alignment.
            print(route,'reversed caption latent identical',outputs[1][1]==outputs[3][1],flush=True)
            prior=gen.read_bytes();old=lat.read_bytes();bad=dict(ck,weights=ck['weights'][:-1]);model.write_text(json.dumps(bad))
            q=run(exe,route,'creator_factorized_generate.nex',d,0,123,2,4,4,1,1,1000)
            assert q.returncode!=0 and gen.read_bytes()==prior and lat.read_bytes()==old
            model.write_bytes(raw);assert enc.read_bytes()==weights
            routes.append((raw,rr,eraw,craw,sraw,single_raw,comparison,outputs))
        if not a.route:assert routes[0]==routes[1]
    print('PASS factorized flow: independent two-layer/two-head training and self-contained prompt generation')
if __name__=='__main__':main()
