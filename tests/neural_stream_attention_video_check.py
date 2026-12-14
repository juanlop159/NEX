"""Train above dense token cap and verify streamed generation with frozen parent."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_motion_fixture import moving_clips
from neural_residual_attention_quality_check import checkpoint
from neural_residual_attention_oracle import bank,losses,sample

def near(a,b,eps=1e-9):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b))

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);ck=checkpoint();ck['mode']=5
    train=moving_clips([(-1,1),(1,-1)],frames=2,w=12,h=12)
    held=moving_clips([(.5,-.5)],frames=2,w=12,h=12)
    n=72;per=36;rows=bank(ck['base'],train,211,1);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);base=d/'residual-attention.json';fit=d/'stream-attention.json';tr=d/'latent-training.json';ho=d/'latent-heldout.json'
        rep=d/'stream-attention-training.json';ev=d/'stream-attention-heldout.json'
        base.write_text(json.dumps(ck));raw=base.read_bytes()
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            tr.write_text(json.dumps(train));ho.unlink(missing_ok=True);fit.unlink(missing_ok=True);rep.unlink(missing_ok=True)
            call(route,'creator_stream_attention_train.nex',-1,211,1,500,1)
            assert not fit.exists() and not rep.exists()
            call(route,'creator_stream_attention_train.nex',0,211,2,500,1)
            trained=fit.read_bytes();rraw=rep.read_bytes();t=json.loads(trained);r=json.loads(rraw);hist=r['loss']
            assert t['base']==ck['base'] and t['mode']==ck['mode'] and t['attention']==ck['attention'] and base.read_bytes()==raw
            assert len(hist)==3 and hist[-1]<hist[0] and all(b<=a for a,b in zip(hist,hist[1:]))
            near([hist[0],hist[-1]],[losses(ck,rows,n,per)[1],losses(t,rows,n,per)[1]])
            assert r['account']==[5184,2,4,720,144,5184]
            ho.write_text(json.dumps(held));call(route,'creator_stream_attention_eval.nex',0,9182);eraw=ev.read_bytes();e=json.loads(eraw)
            test=bank(ck['base'],held,9182,2);b=losses(ck,test,n,per);q=losses(t,test,n,per)
            near([e['before'],e['after'],e['no_attention']],[b[1],q[1],b[0]])
            tr.unlink();ho.unlink()
            # Compare small dense/streamed route with the exact same trained weights.
            base.write_bytes(trained)
            call(route,'creator_residual_attention_generate.nex',0,123,2,4,4,500,-500,2,1,1000)
            call(route,'creator_stream_attention_generate.nex',0,123,2,4,4,500,-500,2,1,1000)
            near(json.loads((d/'attention-sample.json').read_bytes()),json.loads((d/'stream-sample.json').read_bytes()))
            for f in range(2):
                assert read(d/f'attention-frame-{f}.png',4,4)==read(d/f'stream-frame-{f}.png',4,4)
            base.write_bytes(raw)
            # Larger 256-token clip, not accessible to the original dense entry point.
            args=(123,4,16,16,500,-500,1,1,1000)
            call(route,'creator_stream_attention_generate.nex',0,*args)
            expected,im=sample(t,4,16,16,[500,-500],123,1,1,1)
            samplefile=d/'stream-sample.json';sraw=samplefile.read_bytes();near(json.loads(sraw),expected)
            rgb=b''.join(read(d/f'stream-frame-{f}.png',16,16) for f in range(4))
            assert len(rgb)==len(im) and all(abs(x-y)<=1 for x,y in zip(rgb,im))
            pngs=tuple((d/f'stream-frame-{f}.png').read_bytes() for f in range(4))
            call(route,'creator_stream_attention_generate.nex',0,*args)
            assert sraw==samplefile.read_bytes() and pngs==tuple((d/f'stream-frame-{f}.png').read_bytes() for f in range(4))
            q=run(exe,route,'creator_stream_attention_generate.nex',d,0,123,4,17,16,500,-500,1,1,1000)
            assert q.returncode!=0 and samplefile.read_bytes()==sraw
            assert fit.read_bytes()==trained and base.read_bytes()==raw
            routes.append((trained,rraw,eraw,sraw,pngs))
            print(route,'72-token train',hist,'held',e,'256-token clip RGB8 channels',len(rgb),flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS streamed video: above-cap training, dense parity, 256-token generation, deterministic replay')
if __name__=='__main__':main()
