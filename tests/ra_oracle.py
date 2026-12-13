"""Independent appearance reconstruction from linear RGB and explicit lighting descriptors."""
import math

def restore(j,rgb,obs,eligible):
    area=j['height']*j['width'];n=len(obs);ids=j['ids'];chart=list(zip(*[iter(v/1000 for v in j['chart_q1000'])]*3))
    gain=[v/1000 for v in j['gain_q1000']];spec=[v/1000 for v in j['spec_q1000']];radius=j['radius_q1000']/1000
    rgb=[(v/255)**2 for v in rgb];out=rgb.copy();sources=[0]*n;confidence=[0.]*n;support=[0]*n;ages=[0]*n
    for i in range(n):
        if not(j['method'] and j['blend_q1000'] and eligible[i]):continue
        f=i//area;rows=[]
        for k in range(max(0,f-j['horizon'])*area,f*area):
            if not obs[k] or ids[k]!=ids[i] or gain[k]<.2:continue
            colors=rgb[3*k:3*k+3]
            if any(v>=.995 or v<spec[k]-.002 or v>gain[k]+spec[k]+.002 for v in colors):continue
            dist=sum((a-b)**2 for a,b in zip(chart[i],chart[k]));age=f-k//area
            if dist>=radius*radius:continue
            weight=(1-dist/radius**2)*gain[k]/age
            rows.append((dist,k,weight,[max(0,min(1,(v-spec[k])/gain[k])) for v in colors]))
        if not rows:continue
        dist,k,_,_=min(rows,key=lambda r:(r[0],-r[1]));total=math.fsum(r[2] for r in rows)
        mean=[math.fsum(r[2]*r[3][c] for r in rows)/total for c in range(3)]
        variance=math.fsum(r[2]*sum((a-b)**2 for a,b in zip(r[3],mean)) for r in rows)/(3*total)
        conf=min(1,total/2)*(1-dist/radius**2)/(1+20*variance)
        sources[i]=k+1;confidence[i]=conf;support[i]=len(rows);ages[i]=f-k//area
        color=rgb[3*k:3*k+3] if j['method']==1 else [max(0,min(1,gain[i]*a+spec[i])) for a in mean]
        blend=j['blend_q1000']/1000*(conf if j['method']==3 else 1)
        out[3*i:3*i+3]=[(1-blend)*a+blend*b for a,b in zip(rgb[3*i:3*i+3],color)]
    return bytes(math.floor(255*math.sqrt(max(0,min(1,v)))+.5) for v in out),sources,[math.floor(255*v+.5) for v in confidence],support,ages
