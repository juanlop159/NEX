"""Independent direct-coordinate RGB flow, visibility, and objective reference."""
import math
from st_oracle import conv,derivative
from ca_oracle import rng,project
SIZES=(58,58,45,6,6,6,6)
def split(w):
    out=[];i=0
    for n in SIZES:out.append(w[i:i+n]);i+=n
    return out
def pose(t,shift,speed,id):
    k=1 if id==1 else -1
    return (k*(.62+.14*speed)*t+.16*shift,k*(.17+.25*t*t)+.12*shift*t,.72-.07*k,2+.45*k*t)
def visible(x,y,t,shift,speed):
    hits=[]
    for id in (1,2):
        a,b,r,d=pose(t,shift,speed,id)
        if (x-a)**2+(y-b)**2<=r*r:hits.append((d,id,(x-a)/r,(y-b)/r))
    return min(hits) if hits else (4,0,x,y),len(hits)==2

def scene(shape,shift,speed):
    t,h,w=shape;rgb=[];geo=[];ids=[];depth=[];overlap=[];history=[]
    for f in range(t):
        time=2*f/max(1,t-1)-1
        for y in range(h):
            for x in range(w):
                u,v=(2*x+1)/w-1,(2*y+1)/h-1
                (d,id,a,b),oc=visible(u,v,time,shift,speed);ids.append(id);depth.append(d);overlap.append(int(oc));geo.extend((0 if id==0 else 1 if id==1 else -1,a,b,d/4))
                shade=.78+.12*a-.08*b
                rgb.extend((.10+.04*u,.16+.04*v,.24) if not id else (.92*shade,(.30+.12*b)*shade,.12*shade) if id==1 else (.12*shade,(.57+.13*a)*shade,.94*shade))
                source=0
                if f:
                    old=2*(f-1)/max(1,t-1)-1;px,py=u,v
                    if id:
                        aa,bb,*_=pose(time,shift,speed,id);cc,dd,*_=pose(old,shift,speed,id);px+=cc-aa;py+=dd-bb
                    xx,yy=math.floor((px+1)*w/2),math.floor((py+1)*h/2)
                    if 0<=xx<w and 0<=yy<h and visible(px,py,old,shift,speed)[0][1]==id:
                        j=(f-1)*h*w+yy*w+xx
                        if ids[j]==id:source=j+1
                history.append(source)
    return rgb,geo,ids,depth,overlap,history

def state(z,t):return [v for i in range(0,len(z),3) for v in (*z[i:i+3],t)]
def forward(shape,x,geo,w,mode):
    a,b,o,q,k,v,proj=split(w);h=[u+v for u,v in zip(conv(shape,x,a,4,2),conv(shape,geo,b,4,2))];h=[z/(1+abs(z)) for z in h]
    area=shape[1]*shape[2]
    if mode:
        tok=[[math.fsum(h[2*(f*area+i)+c] for i in range(area))/area for c in range(2)] for f in range(shape[0])]
        vv=project(tok,v);qq=project(tok,q) if mode==2 else [[0.,0.]]*len(tok);kk=project(tok,k) if mode==2 else qq
        out=[]
        for qi in qq:
            score=[sum(a*b for a,b in zip(qi,ki))/math.sqrt(2) for ki in kk];p=[math.exp(s-max(score)) for s in score];den=sum(p)
            out.append([sum(a*b[c] for a,b in zip(p,vv))/den for c in range(2)])
        ctx=project(out,proj);h=[a+ctx[i//(2*area)][i%2] for i,a in enumerate(h)]
    return [v-x[4*(i//3)+i%3] for i,v in enumerate(conv(shape,h,o,2,3))]
def objective(shape,sc,pred,target,weights):
    e=[a-b for a,b in zip(pred,target)];area=shape[1]*shape[2];overlap=sc[4];hist=sc[5]
    a=[e[3*i+c]**2 for i in range(len(hist)) if overlap[i] for c in range(3)]
    b=[e[3*i+c]**2 for i in range(area,len(hist)) if hist[i]==0 for c in range(3)]
    d=[(e[3*i+c]-e[3*(j-1)+c])**2 for i,j in enumerate(hist) if j for c in range(3)]
    return sum(ei*ei for ei in e)/len(e)+sum(w*sum(x)/max(1,len(x)) for w,x in zip(weights,(a,b,d)))
def gradient(mode):
    shape=(3,3,3);sc=scene(shape,.35,-.45);u=rng(71,len(sc[0]));x=state([.6*a+.4*b for a,b in zip(u,sc[0])],.4);target=[b-a for a,b in zip(u,sc[0])];w=[(2*x-1)*.15 for x in rng(17,185)]
    f=lambda w:objective(shape,sc,forward(shape,x,sc[1],w,mode),target,(.2,.4,1))
    return [f(w)]+derivative(f,w)
