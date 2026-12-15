"""Independent small joint-flow oracle, no ML runtime required."""
import math

def rows(a,d):return [a[i:i+d] for i in range(0,len(a),d)]
def flat(x):return [v for row in x for v in row]
def linear(x,w,out):
    d=len(x[0]);return [[math.fsum(v*w[k*out+j] for k,v in enumerate(row)) for j in range(out)] for row in x]
def norm(x,mod,eps):
    d=len(x[0]);out=[]
    for row in x:
        mean=math.fsum(row)/d;den=math.sqrt(math.fsum((v-mean)**2 for v in row)/d+eps)
        out.append([(v-mean)/den*(1+mod[d+j])+mod[j] for j,v in enumerate(row)])
    return out
def gated(x,y,mod):
    d=len(x[0]);return [[v+mod[2*d+j]*z for j,(v,z) in enumerate(zip(a,b))] for a,b in zip(x,y)]
def swiglu(x):
    h=len(x[0])//2
    return [[row[j]/(1+math.exp(-row[j]))*row[j+h] for j in range(h)] for row in x]
def rotary(x,ids,axes,heads,hd,theta,inverse=False):
    out=[]
    for row,p in zip(x,ids):
        r=[]
        for h in range(heads):
            off=h*hd
            for a,p0 in zip(axes,p):
                for j in range(0,a,2):
                    angle=(-1 if inverse else 1)*p0/theta**(j/a);u,v=row[off+j:off+j+2]
                    r.extend([u*math.cos(angle)-v*math.sin(angle),u*math.sin(angle)+v*math.cos(angle)])
                off+=a
        out.append(r)
    return out
def qkv(x,gq,gk,heads,hd,eps):
    d=heads*hd;parts=[]
    for part,g in enumerate((gq,gk,None)):
        y=[]
        for row in x:
            z=row[part*d:(part+1)*d]
            if g is not None:
                z=flat([[v*g[j]/math.sqrt(math.fsum(u*u for u in r)/hd+eps) for j,v in enumerate(r)] for r in rows(z,hd)])
            y.append(z)
        parts.append(y)
    return parts
def attention(q,k,v,ids,axes,heads,hd,theta):
    q=rotary(q,ids,axes,heads,hd,theta);k=rotary(k,ids,axes,heads,hd,theta)
    out=[]
    for qr in q:
        y=[]
        for h in range(heads):
            start=h*hd;end=start+hd
            s=[math.fsum(a*b for a,b in zip(qr[start:end],kr[start:end]))/math.sqrt(hd) for kr in k]
            p=[math.exp(z-max(s)) for z in s];den=math.fsum(p)
            y.extend(math.fsum(a*vr[j] for a,vr in zip(p,v))/den for j in range(start,end))
        out.append(y)
    return out
def stack(j):
    heads,hd,h,out,eps,theta=j['cfg'];d=heads*hd;axes=j['axes'];ids=rows(j['ids'],len(axes));img=rows(j['img'],d);txt=rows(j['txt'],d);nt=len(txt)
    im,tm,sm=j['imod'],j['tmod'],j['smod']
    for ip,tp in j['double']:
        iq=qkv(linear(norm(img,im[:3*d],eps),ip[0],3*d),ip[1],ip[2],heads,hd,eps)
        tq=qkv(linear(norm(txt,tm[:3*d],eps),tp[0],3*d),tp[1],tp[2],heads,hd,eps)
        z=attention(*[a+b for a,b in zip(tq,iq)],ids,axes,heads,hd,theta)
        def finish(x,y,p,m):
            r=gated(x,linear(y,p[3],d),m[:3*d])
            return gated(r,linear(swiglu(linear(norm(r,m[3*d:],eps),p[4],2*h)),p[5],d),m[3*d:])
        img=finish(img,z[nt:],ip,im);txt=finish(txt,z[:nt],tp,tm)
    x=txt+img
    for p in j['single']:
        a=linear(norm(x,sm,eps),p[0],3*d+2*h)
        q=qkv([r[:3*d] for r in a],p[1],p[2],heads,hd,eps)
        z=attention(*q,ids,axes,heads,hd,theta);u=swiglu([r[3*d:] for r in a])
        x=gated(x,linear([a+b for a,b in zip(z,u)],p[3],d),sm)
    return flat(linear(norm(x[nt:],j['lastmod']+[0.]*d,eps),j['lastw'],out))
def pack(x,shape):
    f,h,w,c,pt,ph,pw=shape
    return [x[(((t+dt)*h+y+dy)*w+z+dx)*c+ch]
            for t in range(0,f,pt) for y in range(0,h,ph) for z in range(0,w,pw)
            for ch in range(c) for dt in range(pt) for dy in range(ph) for dx in range(pw)]
