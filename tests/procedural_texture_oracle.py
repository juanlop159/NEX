"""Independent periodic texture sampling, using Python integer modular arithmetic."""
import math
def mix(a,b,t):return [(1-t)*x+t*y for x,y in zip(a,b)]
def lattice(i,j,k):
    n=(92821*i+68917*j+2833*k+137)%65521
    return (n*n+31*n+17)%65521/65520
def noise(p):
    q=[math.floor(x) for x in p];t=[x-i for x,i in zip(p,q)]
    w=[x*x*(3-2*x) for x in t]
    # Nested 1-D interpolation rather than summing corner weights.
    a=[]
    for z in range(2):
        b=[]
        for y in range(2):
            l,r=(lattice(q[0]+x,q[1]+y,q[2]+z) for x in range(2))
            b.append(l+(r-l)*w[0])
        a.append(b[0]+(b[1]-b[0])*w[1])
    return a[0]+(a[1]-a[0])*w[2]
def tile(row,p):
    period,axis,w,h,pixels,filter=row[6:]
    u,v=((p[0],p[1]),(p[0],p[2]),(p[1],p[2]))[axis]
    x=(u/(period/1000)%1)*w;y=(v/(period/1000)%1)*h
    def at(i,j):
        s=3*((j%h)*w+i%w);return [v/255 for v in pixels[s:s+3]]
    if filter==0:return at(math.floor(x),math.floor(y))
    x-=.5;y-=.5;i=math.floor(x);j=math.floor(y)
    return mix(mix(at(i,j),at(i+1,j),x-i),mix(at(i,j+1),at(i+1,j+1),x-i),y-j)
def sample(row,s):
    a=s[7]/1000;c=math.cos(a);d=math.sin(a)
    x,y,z=((s[i]-s[i+3])/1000 for i in (1,2,3))
    p=[c*x-d*z,y,d*x+c*z]
    base=[x/1000 for x in row[:3]];color=base
    if len(row)>5:
        kind=row[5]
        if kind==7:color=tile(row,p)
        else:
            q=[x/(row[6]/1000) for x in p];alt=[x/1000 for x in row[7:10]]
            if kind==1:t=sum(math.floor(x) for x in q)%2
            elif kind==2:t=math.floor(q[0])%2
            elif kind==3:t=math.floor(math.hypot(q[0],q[2]))%2
            else:
                t=sum(w*noise([x*f for x in q]) for w,f in ((4,1),(2,2),(1,4)))/7
                if kind==5:t=.5+.5*math.sin(math.tau*(q[0]+.65*t))
                if kind==6:t=.5+.5*math.sin(math.tau*(math.hypot(q[0],q[2])+.25*t))
            color=mix(base,alt,t)
    return color+[row[3]/1000,row[4]/1000]
