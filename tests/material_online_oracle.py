"""Independent membership transition and frozen-frame RGB oracle."""
from material_online_fixture import chart,classify,albedo,dist
from material_causal_chart_oracle import train,oracle

def solve(j,rgb,obs,eligible,seed,p,u):
    area=j['width']*j['height'];t=j['frames'];flags=set(seed['sample_sources'])
    snapshot=dict(seed);samples,model,_,_=train(j,rgb,snapshot,p,None)
    refits=1;hist=[];sizes=[];outputs=[[] for _ in range(8)]
    render_counts=[];update_counts=[]
    for f in range(t):
        lo,hi=f*area,(f+1)*area;active=seed['before_frame']<=f<p['end_frame']
        hist.append(snapshot['sample_sources'][:] if active else []);sizes.append(len(hist[-1]))
        prediction=oracle(j,rgb,eligible,snapshot,p,model)
        outputs[0].extend(prediction[0][3*lo:3*hi])
        for k in range(1,6):outputs[k].extend(prediction[k][lo:hi])
        render_counts.extend(prediction[6][9*f:9*f+9])
        code=[];evicted=[];budget={id:0 for id in range(1,len(seed['charts'])+1)};changes=0
        for i in range(lo,hi):
            out=old=0
            if active:
                out,id,nearest=classify(j,rgb,obs,seed,snapshot,i,u)
                if out in (6,7):
                    count=sum(chart(j,seed,k-1)==id for k in flags)
                    q=albedo(j,rgb,i)
                    conflicting=any(chart(j,seed,k-1)==id and lo<=k-1<i and dist(j,i,k-1)<(u['consistency_radius_q1000']/1000)**2 and max(abs(a-b) for a,b in zip(q,albedo(j,rgb,k-1)))>u['max_delta_q1000'] for k in flags)
                    if conflicting:out=12
                    elif budget[id]>=u['max_add_per_chart_frame']:out=9
                    else:
                        if count>=u['cap_per_chart']:
                            if out==6 and u['replace_nearest'] and nearest in flags:
                                flags.remove(nearest);old=nearest;out=11
                            else:out=8
                        if out in (6,7,11):
                            flags.add(i+1);budget[id]+=1;changes+=1
            elif obs[i]:out=1
            code.append(out);evicted.append(old)
        outputs[6].extend(code);outputs[7].extend(evicted)
        update_counts.extend(code.count(k) for k in range(13))
        if changes:
            snapshot=dict(seed,before_frame=f+1,sample_sources=sorted(flags,key=lambda k:(chart(j,seed,k-1),k)))
            samples,model,_,_=train(j,rgb,snapshot,p,None);refits+=1
    report=dict(schema='nex-material-online-chart/1',before_frame=seed['before_frame'],end_frame=p['end_frame'],learn=u['learn'],refits=refits,final_fit_before_frame=snapshot['before_frame'],memory_sizes=sizes,frame_sources=hist,final_sources=snapshot['sample_sources'],render_counts=render_counts,update_counts=update_counts)
    return outputs,samples,model,report
