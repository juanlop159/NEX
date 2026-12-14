"""Independent integer image and matched temporal change metrics."""
def image_metrics(candidate,base,trend,truth,eligible,status,area,frames):
    out=[0]*(16*(frames+1))
    for i,ok in enumerate(eligible):
        if not ok:continue
        group=1 if status[i]==7 else 2 if status[i]==8 else 3
        values=[1]+[sum((data[3*i+c]-truth[3*i+c])**2 for c in range(3)) for data in (candidate,base,trend)]
        for start in (0,16*(i//area+1)):
            for at in (start,start+4*group):
                for k,x in enumerate(values):out[at+k]+=x
    return out

def temporal_metrics(j,candidate,base,trend,truth,eligible,status,radius,begin,end):
    area=j['width']*j['height'];out=[0]*(12*(j['frames']+1))
    for f in range(begin+1,end):
        for i in range(f*area,(f+1)*area):
            if not eligible[i] or not j['ids'][i]:continue
            matches=[]
            for k in range((f-1)*area,f*area):
                if not eligible[k] or (j['ids'][i],j['faces'][i])!=(j['ids'][k],j['faces'][k]):continue
                d=sum((a-b)**2 for a,b in zip(j['chart'][3*i:3*i+3],j['chart'][3*k:3*k+3]))
                if d<radius*radius:matches.append((d,k))
            if not matches:continue
            k=min(matches)[1]
            group=1 if status[i]>=7 or status[k]>=7 else 2
            values=[1]+[sum(((data[3*i+c]-data[3*k+c])-(truth[3*i+c]-truth[3*k+c]))**2 for c in range(3)) for data in (candidate,base,trend)]
            for start in (0,12*(f+1)):
                for at in (start,start+4*group):
                    for z,x in enumerate(values):out[at+z]+=x
    return out
