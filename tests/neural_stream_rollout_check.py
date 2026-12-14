"""Independent dense trajectory oracle, small NEX parity, and larger streamed training."""
import argparse,json,pathlib,tempfile
from film_test_io import run,read
from neural_motion_fixture import moving_clips
from neural_residual_attention_quality_check import checkpoint
from neural_heun_detail_oracle import bank,loss
from neural_residual_attention_oracle import sample

def near(a,b,eps=1e-9):
    assert len(a)==len(b) and all(abs(x-y)<eps for x,y in zip(a,b)),(a,b)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);ck=checkpoint();ck['mode']=5
    # Nonzero Q/K and output matrices exercise actual learned attention derivatives.
    from neural_residual_attention_oracle import init
    w=init(8,2,2,113);w[-4:]=[.15,-.10,.08,.12];ck['weights']=w
    small=moving_clips([(-1,1)],frames=2,w=4,h=4)
    train=moving_clips([(-1,1)],frames=2,w=12,h=12)
    held=moving_clips([(.5,-.5)],frames=2,w=12,h=12)
    routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);base=d/'residual-attention.json';tr=d/'latent-training.json';ho=d/'latent-heldout.json'
        fit=d/'stream-rollout-attention.json';rep=d/'stream-rollout-training.json';ev=d/'stream-rollout-heldout.json'
        base.write_text(json.dumps(ck));raw=base.read_bytes()
        def call(route,tool,*args):
            q=run(exe,route,tool,d,*args);assert q.returncode==0,(tool,q.stderr);return q
        for route in ((a.route,) if a.route else ('run','interpret')):
            maxerr=0.
            tr.write_text(json.dumps(small))
            for method in (0,1):
                args=(211,2,method,750,1000)
                b=json.loads(call(route,'creator_heun_detail_gradient.nex',*args).stdout)
                q=json.loads(call(route,'creator_stream_rollout_gradient.nex',*args).stdout)
                near(b['metrics'],q['metrics']);near(b['grad'],q['grad'])
            tr.write_text(json.dumps(train));rows=bank(ck,train,211,1)
            for method in (0,1):
                q=json.loads(call(route,'creator_stream_rollout_gradient.nex',211,1,method,750,1000).stdout)
                near(q['metrics'],loss(ck,rows,1,method,.75,1))
                for i in (0,15,16,31,32,47,48,51):
                    old=w[i];eps=1e-5;w[i]=old+eps;plus=loss(ck,rows,1,method,.75,1)[0]
                    w[i]=old-eps;minus=loss(ck,rows,1,method,.75,1)[0];w[i]=old
                    err=abs(q['grad'][i]-(plus-minus)/(2*eps));maxerr=max(err,maxerr);assert err<2e-7
            ho.unlink(missing_ok=True);fit.unlink(missing_ok=True);rep.unlink(missing_ok=True)
            args=(211,1,1,750,1000,1,25,1,0,0)
            call(route,'creator_stream_rollout_train.nex',-1,*args);assert not fit.exists() and not rep.exists()
            call(route,'creator_stream_rollout_train.nex',0,*args)
            trained=fit.read_bytes();t=json.loads(trained);rraw=rep.read_bytes();r=json.loads(rraw);hist=r['metrics']
            assert t['base']==ck['base'] and t['mode']==ck['mode'] and t['attention']==ck['attention']
            assert len(hist)==2 and hist[1][0]<hist[0][0] and base.read_bytes()==raw
            near(hist[0],loss(ck,rows,1,1,.75,1));near(hist[1],loss(t,rows,1,1,.75,1))
            call(route,'creator_stream_rollout_train.nex',0,*args[:-2],1,0)
            g=json.loads(rep.read_bytes());assert all(y<=x for x,y in zip(g['metrics'][0],g['metrics'][1]))
            guarded=fit.read_bytes();guardreport=rep.read_bytes()
            fit.write_bytes(trained);rep.write_bytes(rraw)
            ho.write_text(json.dumps(held));call(route,'creator_stream_rollout_eval.nex',0,9182,1,1,750,1000)
            eraw=ev.read_bytes();e=json.loads(eraw);test=bank(ck,held,9182,2)
            near(e['before'],loss(ck,test,1,1,.75,1));near(e['after'],loss(t,test,1,1,.75,1));near(e['no_attention'],loss(ck,test,1,1,.75,1,0))
            tr.unlink();ho.unlink()
            model=d/'stream-attention.json';model.write_bytes(trained)
            call(route,'creator_stream_attention_generate.nex',0,123,2,12,12,500,-500,1,1,1000)
            lat,rgb=sample(t,2,12,12,[500,-500],123,1,1,1)
            sraw=(d/'stream-sample.json').read_bytes();near(json.loads(sraw),lat)
            pngs=tuple((d/f'stream-frame-{f}.png').read_bytes() for f in range(2))
            actual=b''.join(read(d/f'stream-frame-{f}.png',12,12) for f in range(2))
            assert len(actual)==len(rgb) and all(abs(a-b)<=1 for a,b in zip(actual,rgb))
            assert base.read_bytes()==raw and fit.read_bytes()==trained
            routes.append((trained,rraw,guarded,guardreport,eraw,sraw,pngs))
            print(route,'72-token trajectory max gradient error',maxerr,'train',hist,'held',e,'guard',g,flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS streamed full-trajectory training: dense parity, larger adjoint, guard, held metrics, replay artifacts')
if __name__=='__main__':main()
