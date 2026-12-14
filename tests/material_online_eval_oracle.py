"""Offline scoring independent of NEX; truth is supplied only after inference."""
def compare(candidate,base,online,truth,eligible,base_reason,online_reason,area,frames):
    out=[0]*(20*(frames+1))
    for i,admit in enumerate(eligible):
        b,o=base_reason[i],online_reason[i]
        assert 0<=b<=8 and 0<=o<=8
        assert (b>0 and o>0) if admit else (b==0 and o==0)
        lo=3*i;hi=lo+3
        if b!=6:assert base[lo:hi]==candidate[lo:hi]
        if o!=6:assert online[lo:hi]==candidate[lo:hi]
        if not admit:continue
        group=1 if b==6 and o==6 else 2 if o==6 else 3 if b==6 else 4
        values=[1]+[sum((x-y)**2 for x,y in zip(data[lo:hi],truth[lo:hi])) for data in (candidate,base,online)]
        for start in (0,20*(i//area+1)):
            for offset in (start,start+4*group):
                for k,v in enumerate(values):out[offset+k]+=v
    return out
