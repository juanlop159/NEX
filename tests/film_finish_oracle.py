"""Independent direct 2-D focus and bloom reference in gamma-2 working color."""
import math

def clamp(x,a,b):return min(b,max(a,x))
def finish(rgb,ids,z,w,h,job):
    pixels=[[(c/255)**2 for c in rgb[i:i+3]] for i in range(0,len(rgb),3)]
    focus,band,maxr=job['focus'];focused=[]
    for y in range(h):
        for x in range(w):
            i=y*w+x;r=maxr if z[i]==0 else math.floor(maxr*min(1,abs(z[i]-focus)/band)+.5)
            samples=[((r+1-abs(xx-x))*(r+1-abs(yy-y)),pixels[yy*w+xx])
                     for yy in range(max(0,y-r),min(h,y+r+1)) for xx in range(max(0,x-r),min(w,x+r+1)) if ids[yy*w+xx]==ids[i]]
            total=sum(a for a,b in samples);focused.append([sum(a*b[c] for a,b in samples)/total for c in range(3)])
    exposure,contrast,saturation,*gains=[v/1000 for v in job['grade']];graded=[]
    for p in focused:
        a=[max(0,(x*exposure*g-.18)*contrast+.18) for x,g in zip(p,gains)]
        lum=sum(v*k for v,k in zip(a,(.2126,.7152,.0722)))
        graded.append([max(0,lum+saturation*(v-lum)) for v in a])
    th,r,strength=job['bloom'];glow=[];norm=(r+1)**4
    for y in range(h):
        for x in range(w):
            v=graded[y*w+x];acc=[0.]*3
            for dy in range(-r,r+1):
                for dx in range(-r,r+1):
                    weight=(r+1-abs(dx))*(r+1-abs(dy))/norm
                    p=graded[clamp(y+dy,0,h-1)*w+clamp(x+dx,0,w-1)]
                    for c in range(3):acc[c]+=max(0,p[c]-th/1000)*weight
            glow.append([a+strength*b/1000 for a,b in zip(v,acc)])
    amp,seed=job['grain'];out=[]
    for i,p in enumerate(glow):
        x,y=i%w,i//w;rad=(((2*x+1-w)/w)**2+((2*y+1-h)/h)**2)/2
        gain=1-job['vignette']/1000*rad**2
        k=(92821*x+68917*y+2833*seed+137)%65521;k=(k*k+31*k+17)%65521
        delta=amp*(2*k/65520-1)
        for v in p:
            byte=math.floor(255*math.sqrt(clamp(v*gain,0,1))+.5)
            out.append(math.floor(clamp(byte+delta,0,255)+.5))
    return bytes(out)
