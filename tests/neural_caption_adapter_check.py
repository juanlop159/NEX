"""End-to-end synthetic CLIP text -> learned adapter -> streamed image/video.
The fixture is not a pretrained encoder or a claim of semantic understanding."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from clip_text_check import fixture,reference
from neural_caption_adapter_oracle import unit,fit,predict,evaluate
from neural_residual_attention_quality_check import checkpoint
from neural_residual_attention_oracle import sample

def near(a,b,eps=1e-8):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if isinstance(x,list):near(x,y,eps)
        else:assert abs(x-y)<eps,(x,y)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);routes=[];weights,p,_,_=fixture()
    vocab={c+'</w>':i for i,c in enumerate('abcdefghi')}
    vocab.update({'<|startoftext|>':9,'<|endoftext|>':10})
    cfg=[11,5,2,2,7,2,3]
    def ids(text):return [9,*[ord(c)-97 for c in text.lower().split()],10]
    def feat(text):return unit(reference(p,ids(text))[-4:])
    def labels(text):
        x=feat(text)
        return [round(1000*(.35*x[0]-.4*x[1]+.2*x[2])),round(1000*(-.2*x[0]+.3*x[2]+.4*x[3]))]
    train=['a','b','c','d','e','f','g','h'];held=['i','a b','b a'];confirm=['c d','e f']
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);cfgfile=d/'caption-encoder.json';enc=d/'caption-encoder.safetensors';voc=d/'caption-vocab.json';mer=d/'caption-merges.txt'
        cfgfile.write_text(json.dumps(dict(schema='nex-caption-encoder/1',id='synthetic-clip-v1',cfg=cfg,merge_count=0)))
        enc.write_bytes(weights);voc.write_text(json.dumps(vocab));mer.write_text('#version: 0.2\n')
        meta=dict(id='synthetic-clip-v1',cfg=cfg,merge_count=0,sizes=[enc.stat().st_size,voc.stat().st_size,mer.stat().st_size])
        stream=d/'stream-attention.json';ck=checkpoint();stream.write_text(json.dumps(ck));frozen=stream.read_bytes()
        adapter=d/'caption-adapter.json';report=d/'caption-adapter-training.json';prompt=d/'caption-prompt.txt';gen=d/'caption-generation.json';lat=d/'caption-sample.json'
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        def extract(route,split,names):
            name=('training','heldout','confirmation')[split]
            source=d/f'caption-{name}-labels.json';dest=d/f'caption-{name}-features.json'
            target=[v for s in names for v in labels(s)]
            source.write_text(json.dumps(dict(schema='nex-caption-labels/1',captions=names,conditions_q1000=target)))
            dest.unlink(missing_ok=True)
            call(route,'creator_caption_extract.nex',-1,split);assert not dest.exists()
            call(route,'creator_caption_extract.nex',0,split);actual=json.loads(dest.read_bytes())
            assert actual['schema']=='nex-caption-features/1' and actual['encoder']==meta and actual['rows']==len(names)
            assert actual['conditions_q1000']==target
            near(actual['features'],[v for s in names for v in feat(s)])
            return actual
        for route in ((a.route,) if a.route else ('run','interpret')):
            for pth in d.glob('caption-*-features.json'):pth.unlink()
            data=extract(route,0,train);adapter.unlink(missing_ok=True);report.unlink(missing_ok=True)
            call(route,'creator_caption_adapter_train.nex',-1,100);assert not adapter.exists() and not report.exists()
            call(route,'creator_caption_adapter_train.nex',0,100)
            raw=adapter.read_bytes();m=json.loads(raw);want=fit(data,.0001)
            for key in ('schema','encoder','rows'):assert m[key]==want[key]
            for key in ('anchors','weights','bias','mean_labels'):near(m[key],want[key])
            report_raw=report.read_bytes();rep=json.loads(report_raw);s,r=evaluate(m,data,4);near(rep['summary'],s);near(rep['rows'],r)
            assert s[2]<s[1]
            evals=[]
            for split,names in ((1,held),(2,confirm)):
                dataset=extract(route,split,names);name=('heldout' if split==1 else 'confirmation')
                call(route,'creator_caption_adapter_eval.nex',0,split,4000)
                out=(d/f'caption-adapter-{name}.json').read_bytes();e=json.loads(out);s,r=evaluate(m,dataset,4)
                near(e['summary'],s);near(e['rows'],r);evals.append(out)
                print(route,name,'total/base/adapter/accepted',s[:6],flush=True)
            # Evaluation refuses mismatched encoder identity without overwriting report.
            heldfile=d/'caption-heldout-features.json';saved=heldfile.read_bytes();invalid=json.loads(saved);invalid['encoder']['id']='different-encoder'
            heldfile.write_text(json.dumps(invalid));q=run(exe,route,'creator_caption_adapter_eval.nex',d,0,1,4000)
            assert q.returncode!=0 and (d/'caption-adapter-heldout.json').read_bytes()==evals[0];heldfile.write_bytes(saved)
            # Inference does not read any labeled training/evaluation inputs.
            for pth in (*d.glob('caption-*-features.json'),*d.glob('caption-*-labels.json')):pth.unlink()
            outputs=[]
            for text in ('i','a b','b a'):
                pred=predict(m,feat(text),4);assert pred[0]==1
                prompt.write_text(text);lat.unlink(missing_ok=True);gen.unlink(missing_ok=True)
                for pth in d.glob('caption-frame-*.png'):pth.unlink()
                args=(123,2,4,4,2,1,1000,4000)
                call(route,'creator_caption_generate.nex',-1,*args)
                assert not gen.exists() and not lat.exists() and not list(d.glob('caption-frame-*.png'))
                call(route,'creator_caption_generate.nex',0,*args)
                rawreport=gen.read_bytes();r=json.loads(rawreport);assert r['schema']=='nex-caption-generation/1' and r['status']==1 and r['ids']==ids(text)
                near(r['conditions'],pred[1:3]);near([r['distance_squared']],[pred[3]])
                expected,rgb=sample(ck,2,4,4,[1000*v for v in r['conditions']],123,2,1,1)
                sraw=lat.read_bytes();near(json.loads(sraw),expected)
                pngs=tuple((d/f'caption-frame-{f}.png').read_bytes() for f in range(2))
                actual=b''.join(read(d/f'caption-frame-{f}.png',4,4) for f in range(2))
                assert len(actual)==len(rgb) and all(abs(x-y)<=1 for x,y in zip(actual,rgb))
                call(route,'creator_caption_generate.nex',0,*args);assert lat.read_bytes()==sraw and gen.read_bytes()==rawreport
                outputs.append((rawreport,sraw,pngs))
            assert len(set(o[1] for o in outputs))>1
            # A valid but deliberately remote feature refuses at the strict limit.
            remote=max(held+confirm,key=lambda s:predict(m,feat(s),4)[3]);q=predict(m,feat(remote),.001)
            assert q[0]==2,(remote,q)
            prompt.write_text(remote);lat.unlink();gen.unlink()
            for pth in d.glob('caption-frame-*.png'):pth.unlink()
            call(route,'creator_caption_generate.nex',0,123,2,4,4,2,1,1000,1)
            r=json.loads(gen.read_bytes());assert r['status']==2 and not lat.exists() and not list(d.glob('caption-frame-*.png'))
            refuse=gen.read_bytes();prompt.write_text('unsupported!')
            q=run(exe,route,'creator_caption_generate.nex',d,0,123,2,4,4,2,1,1000,4000)
            assert q.returncode!=0 and gen.read_bytes()==refuse
            assert adapter.read_bytes()==raw and stream.read_bytes()==frozen and enc.read_bytes()==weights
            routes.append((raw,report_raw,evals,outputs,refuse))
        if not a.route:assert routes[0]==routes[1]
    print('PASS caption adapter: CLIP EOT states, independent fit, split evaluation, prompt generation, refusal and replay')
if __name__=='__main__':main()
