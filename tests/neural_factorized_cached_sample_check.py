"""Compare exact cached/uncached sampling on changing prompts, Euler and Heun."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from clip_text_check import fixture,reference
from neural_caption_adapter_oracle import unit
from neural_residual_attention_quality_check import checkpoint
from neural_factorized_oracle import init,sample
from neural_factorized_cached_kernel_check import account,near

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];weights,p,_,_=fixture()
    vocab={c+'</w>':i for i,c in enumerate('abcdefghi')};vocab.update({'<|startoftext|>':9,'<|endoftext|>':10})
    cfg=[11,5,2,2,7,2,3];visual=checkpoint();visual['mode']=5
    def ids(s):return [9,*[ord(c)-97 for c in s.split()],10]
    def context(s):
        x=reference(p,ids(s));return [v for i in range(0,len(x),4) for v in unit(x[i:i+4])]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);enc=d/'caption-encoder.safetensors';voc=d/'caption-vocab.json';mer=d/'caption-merges.txt'
        enc.write_bytes(weights);voc.write_text(json.dumps(vocab));mer.write_text('#version: 0.2\n')
        (d/'caption-encoder.json').write_text(json.dumps(dict(schema='nex-caption-encoder/1',id='synthetic-cache-v1',cfg=cfg,merge_count=0)))
        meta=dict(id='synthetic-cache-v1',cfg=cfg,merge_count=0,sizes=[enc.stat().st_size,voc.stat().st_size,mer.stat().st_size])
        c=[8,4,2,3,2,2,2,4];w=init(c,73);w[-6:]=[(i-2)/9 for i in range(6)]
        ck=dict(schema='nex-factorized-flow/1',base=visual,encoder=meta,config=c,weights=w)
        model=d/'factorized-flow.json';model.write_text(json.dumps(ck));raw=model.read_bytes()
        prompt=d/'caption-prompt.txt';lat=d/'cached-factorized-sample.json';gen=d/'cached-factorized-generation.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            results=[]
            for text,f,ww,hh,steps,method,gain in (('a b',2,4,4,2,0,1000),('b a',2,4,4,2,1,1000),('i',1,4,2,1,1,1000),('a b',2,4,4,2,1,0),('b a',2,4,4,2,1,0)):
                prompt.write_text(text);args=(123,f,ww,hh,steps,method,gain)
                lat.unlink(missing_ok=True);gen.unlink(missing_ok=True)
                for pth in d.glob('cached-factorized-frame-*.png'):pth.unlink()
                call(route,'creator_factorized_cached_generate.nex',-1,*args)
                assert not lat.exists() and not gen.exists() and not list(d.glob('cached-factorized-frame-*.png'))
                call(route,'creator_factorized_generate.nex',0,*args)
                call(route,'creator_factorized_cached_generate.nex',0,*args)
                s=lat.read_bytes();assert s==(d/'factorized-sample.json').read_bytes()
                pngs=tuple((d/f'cached-factorized-frame-{j}.png').read_bytes() for j in range(f))
                assert pngs==tuple((d/f'factorized-frame-{j}.png').read_bytes() for j in range(f))
                gr=gen.read_bytes();r=json.loads(gr)
                assert r['ids']==ids(text) and r['account']==account(c,f*ww*hh//4,len(ids(text)),steps,method,gain/1000)
                expected,rgb=sample(ck,context(text),f,ww,hh,123,steps,method,gain/1000)
                near(json.loads(s),expected);actual=b''.join(read(d/f'cached-factorized-frame-{j}.png',ww,hh) for j in range(f))
                assert len(actual)==len(rgb) and all(abs(x-y)<=1 for x,y in zip(actual,rgb))
                call(route,'creator_factorized_cached_generate.nex',0,*args);assert s==lat.read_bytes() and gr==gen.read_bytes()
                results.append((gr,s,pngs));print(route,text,'method',method,'gain',gain,'account',r['account'],flush=True)
            assert results[-1][1:]==results[-2][1:]
            old=gen.read_bytes();last=lat.read_bytes();prompt.write_text('unsupported!')
            q=run(exe,route,'creator_factorized_cached_generate.nex',d,0,123,2,4,4,2,1,1000)
            assert q.returncode!=0 and old==gen.read_bytes() and last==lat.read_bytes()
            assert model.read_bytes()==raw and enc.read_bytes()==weights
            routes.append(results)
        if not a.route:assert routes[0]==routes[1]
    print('PASS cached factorized sample: exact uncached latents/PNG, both samplers, prompt-specific cache and replay')
if __name__=='__main__':main()
