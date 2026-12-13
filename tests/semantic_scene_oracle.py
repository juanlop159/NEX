"""Independent geometric reference, using closest-point sphere intersections."""
import math

def dot(a,b): return sum(x*y for x,y in zip(a,b))
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def mul(a,s): return tuple(x*s for x in a)
def unit(a): return mul(a,1/math.sqrt(dot(a,a)))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def mix(a,b,t): return add(mul(a,1-t),mul(b,t))
def rnd(x): return math.floor(x+.5)
def clamp(x,a,b): return min(b,max(a,x))
def pose(job,i):
    t=i/max(1,job['frames']-1); c=job['camera']
    eye=mul(mix(c[:3],c[3:6],t),.001)
    forward=unit(sub(mul(c[6:9],.001),eye));right=unit(cross(forward,(0,1,0)));up=cross(right,forward)
    spheres=[(r[0],mul(mix(r[1:4],r[4:7],t),.001),r[7]*.001,mul(r[8:11],.001),r[11]*.001) for r in job['objects']]
    return (eye,forward,right,up,c[9]*.001),spheres

def ray(cam,w,h,x,y):
    _,f,r,u,k=cam
    return unit(add(f,add(mul(r,(2*x-w)/(h*k)),mul(u,(h-2*y)/(h*k)))))

def project(cam,w,h,p):
    eye,f,r,u,k=cam; v=sub(p,eye); z=dot(v,f)
    if z<=1e-6:return (0,0,0)
    return (w/2+h*k*dot(v,r)/(2*z),h/2-h*k*dot(v,u)/(2*z),z)

def hit(eye,d,spheres,ground):
    candidates=[]
    for obj in spheres:
        identity,c,r,*_=obj; center=sub(c,eye); mid=dot(center,d)
        perpendicular=sub(center,mul(d,mid)); gap=r*r-dot(perpendicular,perpendicular)
        if gap<0:continue
        half=math.sqrt(gap)
        for t in (mid-half,mid+half):
            if t>1e-5:
                candidates.append((t,identity,obj));break
    if abs(d[1])>1e-8:
        t=(ground[0]-eye[1])/d[1]
        if t>1e-5:candidates.append((t,255,None))
    return min(candidates,key=lambda a:(a[0],a[1])) if candidates else (0,0,None)

def pixel(job,cam,spheres,prior,x,y):
    w,h=job['width'],job['height'];eye=cam[0]; d=ray(cam,w,h,x,y)
    ground=(job['ground'][0]*.001,mul(job['ground'][1:],.001))
    light=unit(job['light'][:3]); intensity,ambient=mul(job['light'][3:],.001)
    distance,identity,obj=hit(eye,d,spheres,ground)
    flow=(128,128,0);normal=depth=(0,0,0)
    if identity:
        point=add(eye,mul(d,distance))
        if obj:
            n=mul(sub(point,obj[1]),1/obj[2]); color=obj[3];gloss=obj[4]
        else:
            n=(0,1 if d[1]<0 else -1,0);color=ground[1];gloss=0.
        lambert=max(0,dot(n,light)); highlight=0.
        if lambert>0:
            if hit(add(point,mul(n,1e-4)),light,spheres,ground)[1]:lambert=0.
            else:
                half=sub(light,d)
                if dot(half,half)>1e-12:highlight=gloss*max(0,dot(n,unit(half)))**16*intensity
        color=add(mul(color,ambient+lambert*intensity),(highlight,)*3)
        z=rnd(clamp(dot(sub(point,eye),cam[1])*1000,0,16777215)); depth=(z>>16,(z>>8)&255,z&255)
        normal=tuple(rnd(127.5*(1+clamp(v,-1,1))) for v in n)
        if prior:
            pc,ps=prior; previous=point
            if obj:
                old=next(o for o in ps if o[0]==identity);previous=add(point,sub(old[1],obj[1]))
            px,py,pz=project(pc,w,h,previous)
            if pz>0 and 0<=px<w and 0<=py<h:
                delta=sub(previous,pc[0]);dist=math.sqrt(dot(delta,delta));old_t,old_id,_=hit(pc[0],unit(delta),ps,ground)
                dx,dy=x-px,y-py
                if old_id==identity and abs(old_t-dist)<=1e-5*max(1,dist) and abs(dx)<=31.75 and abs(dy)<=31.75:
                    flow=(rnd(128+4*dx),rnd(128+4*dy),255)
    else:color=mix((.7,.76,.83),(.12,.23,.43),clamp(d[1]*.5+.5,0,1))
    rgb=tuple(rnd(255*math.sqrt(clamp(v,0,1))) for v in color)
    return rgb,(identity,)*3,depth,normal,flow

def frame(job,i):
    cam,spheres=pose(job,i);prior=pose(job,i-1) if i else None
    result=[bytearray() for _ in range(5)]
    for y in range(job['height']):
        for x in range(job['width']):
            for out,p in zip(result,pixel(job,cam,spheres,prior,x+.5,y+.5)):out.extend(p)
    return list(map(bytes,result))
