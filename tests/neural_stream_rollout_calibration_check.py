"""Compare streamed calibration against independent dense forward on 72 tokens."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_residual_attention_quality_check import checkpoint
from neural_residual_attention_oracle import sample
from neural_heun_calibration_oracle import select,score,guard

def dataset(ck,cond,seed,gain):
    _,rgb=sample(ck,2,12,12,cond,seed,1,1,gain)
    return dict(schema='nex-latent-clips/1',clips=1,frames=2,width=12,height=12,conditions_q1000=cond,rgb8=rgb)
def close(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if isinstance(x,list):close(x,y)
        else:assert abs(x-y)<1e-9,(x,y)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);fit=checkpoint();fit['mode']=5;base=dict(fit,weights=[0.]*len(fit['weights']));routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'residual-attention.json';f=d/'stream-rollout-attention.json'
        b.write_text(json.dumps(base));f.write_text(json.dumps(fit));frozen=(b.read_bytes(),f.read_bytes())
        cal=d/'latent-calibration.json';confirm=d/'latent-confirmation.json'
        cr=d/'stream-rollout-calibration.json';rr=d/'stream-rollout-confirmation.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            results=[]
            for target_gain in (1,0):
                job=dataset(fit,[1000,0],123,target_gain);cal.write_text(json.dumps(job));confirm.unlink(missing_ok=True);cr.unlink(missing_ok=True)
                expected=select(base,fit,job,(123,124),1,1);best=expected['selected_gain_q1000']
                if target_gain==0:assert best==-1
                q=run(exe,route,'creator_stream_rollout_calibrate.nex',d,0,1,1,123,124);assert q.returncode==0,q.stderr
                raw=cr.read_bytes();r=json.loads(raw);assert r['schema']=='nex-stream-rollout-calibration/1' and r['selected_gain_q1000']==best
                close(r['baseline'],expected['baseline']);close(r['trials'],expected['trials'])
                cal.unlink();job=dataset(fit,[750,-500],311,target_gain);confirm.write_text(json.dumps(job));rr.unlink(missing_ok=True)
                q=run(exe,route,'creator_stream_rollout_confirm.nex',d,-1,1,1,311,312,best);assert q.returncode==0 and not rr.exists(),q.stderr
                q=run(exe,route,'creator_stream_rollout_confirm.nex',d,0,1,1,311,312,best);assert q.returncode==0,q.stderr
                prior=rr.read_bytes();r=json.loads(prior);br=score(base,job,(311,312),1,1,1)
                qr=br if best==-1 else score(fit,job,(311,312),1,1,best/1000)
                assert r['schema']=='nex-stream-rollout-confirmation/1' and r['selected_gain_q1000']==best and r['guard_pass']==int(guard(br,qr))
                close(r['baseline'],br);close(r['selected'],qr)
                q=run(exe,route,'creator_stream_rollout_confirm.nex',d,0,1,1,311,311,best)
                assert q.returncode!=0 and rr.read_bytes()==prior
                assert cr.read_bytes()==raw and (b.read_bytes(),f.read_bytes())==frozen
                results.append((raw,prior));print(route,'72-token constructed gain',target_gain,'selected',best,'confirmation',r['guard_pass'],flush=True)
            routes.append(results)
        if not a.route:assert routes[0]==routes[1]
    print('PASS streamed calibration, independent dense oracle and separate confirmation')
if __name__=='__main__':main()
