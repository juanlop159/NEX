"""Synthetic CLIP full token extraction, paired RGB training, and prompt generation."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from clip_text_check import fixture,reference
from neural_caption_adapter_oracle import unit
from neural_motion_fixture import moving_clips
from neural_residual_attention_quality_check import checkpoint
from neural_token_cross_oracle import init,bank,loss,evaluate,sample,scores
from neural_latent_oracle import init as mlp_init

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
    cfg=[11,5,2,2,7,2,3];visual=checkpoint();visual['mode']=5
    # Nonconstant RGB-dependent latents; the original calibration fixture has a zero encoder.
    visual['base']['encoder']=mlp_init(12,2,2,91)
    def ids(s):return [9,*[ord(c)-97 for c in s.lower().split()],10]
    def context(s):
        x=reference(p,ids(s));return [v for i in range(0,len(x),4) for v in unit(x[i:i+4])]
    def clips(texts,conditions):
        j=moving_clips(conditions,frames=2,w=4,h=4);j.pop('conditions_q1000');j['schema']='nex-caption-clips/1';j['captions']=texts;return j
    train=clips(['a','b c','d','e f'],[(-1,-1),(-1,1),(1,-1),(1,1)])
    held=clips(['a b','b a'],[(-.5,.5),(.5,-.5)])
    confirm=clips(['c d','e'],[(-.75,.25),(.25,-.75)])
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);enc=d/'caption-encoder.safetensors';voc=d/'caption-vocab.json';mer=d/'caption-merges.txt'
        enc.write_bytes(weights);voc.write_text(json.dumps(vocab));mer.write_text('#version: 0.2\n')
        (d/'caption-encoder.json').write_text(json.dumps(dict(schema='nex-caption-encoder/1',id='synthetic-cross-v1',cfg=cfg,merge_count=0)))
        meta=dict(id='synthetic-cross-v1',cfg=cfg,merge_count=0,sizes=[enc.stat().st_size,voc.stat().st_size,mer.stat().st_size])
        base=d/'stream-attention.json';base.write_text(json.dumps(visual));frozen=base.read_bytes()
        model=d/'token-cross-flow.json';report=d/'token-cross-training.json';prompt=d/'caption-prompt.txt';lat=d/'token-sample.json';gen=d/'token-generation.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        def extract(route,split,j):
            name=('training','heldout','confirmation')[split];path=d/f'token-{name}-captions.json';dest=d/f'token-{name}.json'
            path.write_text(json.dumps(j));dest.unlink(missing_ok=True)
            call(route,'creator_token_context_extract.nex',0,split)
            got=json.loads(dest.read_bytes())
            assert got['schema']=='nex-token-clips/1' and got['encoder']==meta
            for key in ('clips','frames','width','height','rgb8'):assert got[key]==j[key]
            near(got['contexts'],[context(s) for s in j['captions']])
            return got
        for route in ((a.route,) if a.route else ('run','interpret')):
            base.write_bytes(frozen)
            for name in ('token-heldout.json','token-confirmation.json'): (d/name).unlink(missing_ok=True)
            data=extract(route,0,train);models=[];results=[]
            for mode in (0,1):
                model.unlink(missing_ok=True);report.unlink(missing_ok=True)
                args=(73,3,mode,4,500,1)
                call(route,'creator_token_cross_train.nex',-1,*args);assert not model.exists() and not report.exists()
                call(route,'creator_token_cross_train.nex',0,*args)
                raw=model.read_bytes();rr=report.read_bytes();ck=json.loads(raw);hist=json.loads(rr)['loss']
                assert ck['base']==visual and ck['encoder']==meta and ck['mode']==mode and ck['attention']==3
                initial=dict(ck,weights=init(8,4,3,2,73));rows=bank(ck,data,73,1)
                near([hist[0],hist[-1]],[loss(initial,rows)[1],loss(ck,rows)[1]])
                assert rows[0][3]!=rows[1][3]
                assert len(hist)==5 and hist[-1]<hist[0] and all(b<=a for a,b in zip(hist,hist[1:]))
                assert base.read_bytes()==frozen;models.append((raw,rr,ck,hist))
            h=extract(route,1,held);c=extract(route,2,confirm)
            for raw,rr,ck,hist in models:
                model.write_bytes(raw)
                call(route,'creator_token_cross_eval.nex',0,1,9182);eraw=(d/'token-cross-heldout.json').read_bytes()
                near(json.loads(eraw)['velocity_mse'],evaluate(ck,h,9182))
                assert json.loads(eraw)['distinct_swapped_clips']==sum(v!=h['contexts'][(i+1)%h['clips']] for i,v in enumerate(h['contexts']))
                call(route,'creator_token_cross_eval.nex',0,2,311);craw=(d/'token-cross-confirmation.json').read_bytes()
                near(json.loads(craw)['velocity_mse'],evaluate(ck,c,311))
                assert json.loads(craw)['distinct_swapped_clips']==sum(v!=c['contexts'][(i+1)%c['clips']] for i,v in enumerate(c['contexts']))
                call(route,'creator_token_cross_score.nex',0,2,1,123,124);sraw=(d/'token-cross-score.json').read_bytes()
                near(json.loads(sraw)['rows'],scores(ck,c,(123,124),2,1))
                assert json.loads(sraw)['distinct_swapped_clips']==json.loads(craw)['distinct_swapped_clips']
                results.append((raw,rr,eraw,craw,sraw))
                print(route,'mode',ck['mode'],'train',hist,'held neutral/matched/swapped/uniform',json.loads(eraw)['velocity_mse'],'confirmation RGB/detail/change',json.loads(sraw)['rows'],flush=True)
            raw,rr,ck,_=models[-1];model.write_bytes(raw)
            # Malformed encoder or overlong contexts must not overwrite a valid evaluation.
            heldpath=d/'token-heldout.json';heldraw=heldpath.read_bytes();evpath=d/'token-cross-heldout.json';evraw=evpath.read_bytes()
            for bad in (dict(h,encoder=dict(meta,id='wrong-encoder')),dict(h,contexts=[h['contexts'][0]*3,h['contexts'][1]])):
                heldpath.write_text(json.dumps(bad))
                q=run(exe,route,'creator_token_cross_eval.nex',d,0,1,9182)
                assert q.returncode!=0 and evpath.read_bytes()==evraw
            heldpath.write_bytes(heldraw)
            # Generation requires neither labeled clips nor the separate visual checkpoint.
            for pth in (*d.glob('token-*-captions.json'),*(d/n for n in ('token-training.json','token-heldout.json','token-confirmation.json'))):pth.unlink()
            base.unlink();outputs=[]
            for text in ('a b','b a','i'):
                prompt.write_text(text)
                for gain in (0,1000):
                    args=(123,2,4,4,2,1,gain)
                    gen.unlink(missing_ok=True);lat.unlink(missing_ok=True)
                    for pth in d.glob('token-frame-*.png'):pth.unlink()
                    call(route,'creator_token_cross_generate.nex',-1,*args)
                    assert not gen.exists() and not lat.exists() and not list(d.glob('token-frame-*.png'))
                    call(route,'creator_token_cross_generate.nex',0,*args)
                    gr=gen.read_bytes();sraw=lat.read_bytes();assert json.loads(gr)['ids']==ids(text)
                    expected,rgb=sample(ck,context(text),2,4,4,123,2,1,gain/1000)
                    near(json.loads(sraw),expected)
                    pngs=tuple((d/f'token-frame-{f}.png').read_bytes() for f in range(2))
                    actual=b''.join(read(d/f'token-frame-{f}.png',4,4) for f in range(2))
                    assert len(actual)==len(rgb) and all(abs(x-y)<=1 for x,y in zip(actual,rgb))
                    call(route,'creator_token_cross_generate.nex',0,*args);assert lat.read_bytes()==sraw and gen.read_bytes()==gr
                    outputs.append((gr,sraw,pngs))
            assert outputs[0][1:]==outputs[2][1:]==outputs[4][1:]  # exact neutral identity across captions
            assert outputs[1][1]!=outputs[3][1]  # constructed prompt-order control
            prior=gen.read_bytes();old=lat.read_bytes();prompt.write_text('unsupported!')
            q=run(exe,route,'creator_token_cross_generate.nex',d,0,123,2,4,4,2,1,1000)
            assert q.returncode!=0 and gen.read_bytes()==prior and lat.read_bytes()==old
            assert model.read_bytes()==raw and enc.read_bytes()==weights
            routes.append((results,outputs))
        if not a.route:assert routes[0]==routes[1]
    print('PASS full-token CLIP cross flow: paired training, ablation, held generation and independent sampler')
if __name__=='__main__':main()
