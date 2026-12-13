"""Independent plane/Gram-matrix triangle intersection (no object AABBs)."""
import math
from semantic_scene_oracle import add,sub,mul,dot,cross,unit,mix,project,ray,rnd,clamp

def yaw(v,a):
    c,s=math.cos(a),math.sin(a)
    return (c*v[0]+s*v[2],v[1],-s*v[0]+c*v[2])

def state(job,i):
    t=i/max(1,job["frames"]-1);c=job["camera"]
    eye=mul(mix(c[:3],c[3:6],t),.001)
    forward=unit(sub(mul(c[6:9],.001),eye));right=unit(cross(forward,(0,1,0)))
    cam=(eye,forward,right,cross(right,forward),c[9]*.001)
    triangles=[];positions={}
    for row in job["objects"]:
        identity=row[0];p=mul(mix(row[1:4],row[4:7],t),.001);angle=(row[10]+t*(row[11]-row[10]))*.001 if len(row)==12 else 0.
        positions[identity]=(p,angle)
        vertices=[add(p,yaw(mul(row[8][j:j+3],.001),angle)) for j in range(0,len(row[8]),3)]
        faces=row[9]
        for j in range(0,len(faces),3):
            a,b,c=(vertices[k] for k in faces[j:j+3])
            e,f=sub(b,a),sub(c,a);n=unit(cross(e,f))
            triangles.append((identity,row[7],a,e,f,n))
    return cam,triangles,positions

def hit(origin,direction,triangles,limit=1e6):
    candidates=[]
    for identity,material,a,e,f,n in triangles:
        den=dot(n,direction)
        if abs(den)<1e-13:continue
        distance=dot(n,sub(a,origin))/den
        if not 1e-5<distance<limit:continue
        p=add(origin,mul(direction,distance));v=sub(p,a)
        ee,ef,ff=dot(e,e),dot(e,f),dot(f,f)
        ve,vf=dot(v,e),dot(v,f);det=ee*ff-ef*ef
        u=(ve*ff-vf*ef)/det;w=(vf*ee-ve*ef)/det
        if u<0 or w<0 or u+w>1:continue
        normal=n if den<=0 else mul(n,-1)
        candidates.append((distance,identity,material,p,normal))
    return min(candidates,key=lambda h:(h[0],h[1])) if candidates else None

def passes(job,cam,triangles,positions,prior,x,y):
    w,h=job["width"],job["height"];direction=ray(cam,w,h,x,y)
    result=hit(cam[0],direction,triangles)
    if result is None:return ((0,0,0),(0,0,0),(0,0,0),(128,128,0))
    distance,identity,_,point,normal=result
    z=rnd(clamp(dot(sub(point,cam[0]),cam[1])*1000,0,16777215))
    depth=(z>>16,(z>>8)&255,z&255);normals=tuple(rnd(127.5*(1+clamp(v,-1,1))) for v in normal)
    motion=(128,128,0)
    if prior:
        pc,pt,pp=prior
        current,angle=positions[identity];prev,oldangle=pp[identity]
        old=add(prev,yaw(yaw(sub(point,current),-angle),oldangle))
        px,py,pz=project(pc,w,h,old)
        if pz>0 and 0<=px<w and 0<=py<h:
            delta=sub(old,pc[0]);d=math.sqrt(dot(delta,delta));previous=hit(pc[0],unit(delta),pt,d+1e-4*max(1,d))
            dx,dy=x-px,y-py
            if previous and previous[1]==identity and abs(previous[0]-d)<=1e-5*max(1,d) and abs(dx)<=31.75 and abs(dy)<=31.75:
                motion=(rnd(128+4*dx),rnd(128+4*dy),255)
    return (identity,)*3,depth,normals,motion

def frame(job,i):
    cam,tri,pos=state(job,i);prior=state(job,i-1) if i else None
    out=[bytearray() for _ in range(4)]
    for y in range(job["height"]):
        for x in range(job["width"]):
            for buf,value in zip(out,passes(job,cam,tri,pos,prior,x+.5,y+.5)):buf.extend(value)
    return list(map(bytes,out))
