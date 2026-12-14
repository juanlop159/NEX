"""Constructed positive and negative calibration controls, with separate confirmation."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_residual_attention_quality_check import checkpoint,dataset
from neural_heun_calibration_oracle import select,score,guard

def close(a,b):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if isinstance(x,list):close(x,y)
        else:assert abs(x-y)<1e-9,(x,y)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);fit=checkpoint()
    base=dict(fit,weights=[0.]*len(fit['weights']));seeds=(123,124);routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);b=d/'residual-attention.json';f=d/'heun-detail-attention.json'
        b.write_text(json.dumps(base));f.write_text(json.dumps(fit));frozen=(b.read_bytes(),f.read_bytes())
        cal=d/'latent-calibration.json';confirm=d/'latent-confirmation.json'
        cr=d/'heun-detail-calibration.json';rr=d/'heun-detail-confirmation.json'
        for route in ((a.route,) if a.route else ('run','interpret')):
            outputs=[]
            for target_gain in (1,0):
                job=dataset(fit,[1000,0],seeds[0],target_gain)
                cal.write_text(json.dumps(job));confirm.unlink(missing_ok=True);cr.unlink(missing_ok=True)
                expected=select(base,fit,job,seeds,4,1);best=expected['selected_gain_q1000']
                assert best==(1000 if target_gain else -1),expected
                q=run(exe,route,'creator_heun_detail_calibrate.nex',d,-1,4,1,*seeds)
                assert q.returncode==0 and not cr.exists(),q.stderr
                q=run(exe,route,'creator_heun_detail_calibrate.nex',d,0,4,1,*seeds);assert q.returncode==0,q.stderr
                raw=cr.read_bytes();r=json.loads(raw)
                assert r['schema']==expected['schema'] and r['selected_gain_q1000']==best
                close(r['baseline'],expected['baseline']);close(r['trials'],expected['trials'])
                cal.unlink();job=dataset(fit,[750,-500],311,target_gain);confirm.write_text(json.dumps(job));rr.unlink(missing_ok=True)
                args=(4,1,311,312,best)
                q=run(exe,route,'creator_heun_detail_confirm.nex',d,-1,*args);assert q.returncode==0 and not rr.exists(),q.stderr
                q=run(exe,route,'creator_heun_detail_confirm.nex',d,0,*args);assert q.returncode==0,q.stderr
                prior=rr.read_bytes();r=json.loads(prior);br=score(base,job,(311,312),4,1,1);qr=br if best==-1 else score(fit,job,(311,312),4,1,best/1000)
                assert r['schema']=='nex-heun-detail-confirmation/1' and r['selected_gain_q1000']==best and r['guard_pass']==int(guard(br,qr))
                close(r['baseline'],br);close(r['selected'],qr)
                for bad in ((4,1,311,311,best),(4,1,311,312,123)):
                    q=run(exe,route,'creator_heun_detail_confirm.nex',d,0,*bad)
                    assert q.returncode!=0 and rr.read_bytes()==prior
                assert cr.read_bytes()==raw and (b.read_bytes(),f.read_bytes())==frozen
                outputs.append((raw,prior))
                print(route,'constructed gain',target_gain,'selected',best,'guard',r['guard_pass'],flush=True)
            routes.append(outputs)
        if not a.route:assert routes[0]==routes[1]
    print('PASS detail calibration: all-metric guard, original-checkpoint fallback, independent confirmation')
if __name__=='__main__':main()
