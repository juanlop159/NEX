"""Independent dense hat-basis reference for sparse multi-chart material fields."""
import math

def hats(side,x,y):
    u=(x+1)*(side-1)/2;v=(y+1)*(side-1)/2
    return [max(0,1-abs(u-i))*max(0,1-abs(v-j)) for j in range(side) for i in range(side)]

def fit(job):
    s=job['side'];charts=job['charts'];mass=[];count=[];rgb=[];var=[]
    rows=[(id,hats(s,x/1000,y/1000),[c/1000 for c in col],w/1000) for id,(x,y),col,w in zip(job['ids'],zip(*[iter(job['xy_q1000'])]*2),zip(*[iter(job['rgb_q1000'])]*3),job['weight_q1000'])]
    for id in range(1,charts+1):
        for k in range(s*s):
            samples=[(h[k]*w,c) for i,h,c,w in rows if i==id and h[k]>0];m=math.fsum(a for a,_ in samples);mass.append(m);count.append(len(samples))
            mean=[math.fsum(a*c[j] for a,c in samples)/m if m else 0 for j in range(3)];rgb.extend(mean)
            var.append(math.fsum(a*sum((c[j]-mean[j])**2 for j in range(3))/3 for a,c in samples)/m if m else 0)
    return dict(side=s,charts=charts,mass=mass,count=count,rgb=rgb,variance=var)

def render(m,id,w,h,mass,count,var):
    s=m['side'];rgb=[];mask=[];offset=(id-1)*s*s
    for y in range(h):
        for x in range(w):
            rows=[(offset+k,a) for k,a in enumerate(hats(s,2*(x+.5)/w-1,2*(y+.5)/h-1)) if a>0]
            ok=all(m['mass'][k]>=mass and m['count'][k]>=count and m['variance'][k]<=var for k,a in rows)
            rgb.extend(math.floor(255*max(0,min(1,math.fsum(a*m['rgb'][3*k+c] for k,a in rows)))+.5) if ok else 0 for c in range(3));mask.extend([255*ok]*3)
    return bytes(rgb),bytes(mask)
