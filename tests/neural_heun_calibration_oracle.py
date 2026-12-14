"""Held calibration and confirmation oracle; do not select on final targets."""
from neural_residual_attention_oracle import sample
from neural_heun_detail_oracle import metrics

def score(ck,job,seeds,steps,method,gain):
    f,w,h=job['frames'],job['width'],job['height'];stride=f*w*h*3
    rows=[]
    for clip in range(job['clips']):
        cond=job['conditions_q1000'][2*clip:2*clip+2];truth=job['rgb8'][clip*stride:(clip+1)*stride]
        for seed in seeds:
            _,rgb=sample(ck,f,w,h,cond,seed,steps,method,gain)
            rows.append([clip,seed,*metrics(rgb,truth,f,w,h,1,1)[1:]])
    return rows

def guard(base,trial):
    assert len(base)==len(trial)
    assert all(a[:2]==b[:2] for a,b in zip(base,trial))
    return all(all(v<=u for u,v in zip(a[2:],b[2:])) for a,b in zip(base,trial))

def sums(rows):
    return [sum(r[i] for r in rows) for i in range(2,7)]

def select(base,fit,job,seeds,steps,method):
    b=score(base,job,seeds,steps,method,1);s=sums(b);best=-1;bestloss=sum(s[:3]);trials=[]
    for gain in (0,250,500,750,1000):
        q=score(fit,job,seeds,steps,method,gain/1000);v=sums(q);passed=guard(b,q)
        trials.append([gain,int(passed),*v]);loss=sum(v[:3])
        if passed and loss<bestloss:best,bestloss=gain,loss
    return dict(schema='nex-heun-detail-calibration/1',selected_gain_q1000=best,baseline=s,trials=trials)
