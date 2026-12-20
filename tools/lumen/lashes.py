"""An optional blink material driven by the same shot's open and closed lids."""
import numpy as np
from eyelid import X,Y,local,lookup
from chart import full,smooth
from light import gray,blur


def trace(shut,awake):
    x=X[0]
    close=gray(shut.rgb)
    # The seam must sit below the original aperture centre. Estimate the
    # location from the skin around a trough, regularized toward a shallow arc.
    arc=1.22-.63*x*x
    offset=Y-arc
    depth=(.55*np.roll(close,9,0)+.45*np.roll(close,-9,0))-close
    score=np.where((abs(offset)<.76)&(shut.valid>.99),depth-11*offset**2,-1e3)
    row=score.argmax(0)
    w=np.clip(score.max(0)/24,0,1)*smooth((.94-abs(x))/.25)
    basis=np.stack([np.ones_like(x),x,x*x],1)
    normal=basis.T*w
    residual=np.linalg.solve(normal@basis+np.diag([3.,6.,9.]),
                             normal@offset[row,np.arange(len(x))])
    curve=arc+np.clip(basis@residual,-.56,.62)
    # Use only a narrow band around the open upper rim. Measure relative
    # density to preserve each eye's different exposure and pigment.
    open_y=gray(awake.rgb)
    rim=Y+1-.75*x*x
    dark=np.min(np.where((abs(rim)<.42)&(awake.valid>.99),open_y,255),0)
    field=np.median(open_y[68:81],axis=0)
    ink=np.clip((field-dark)/(field+12),0,.90)
    # Measure the trough the shot already contains.
    i=np.arange(len(x))
    c=np.rint(42+18*curve).astype(int)
    cut=close[c,i]
    baseline=close[c-9,i]*.55+close[c+9,i]*.45
    present=np.clip((baseline-cut)/(baseline+8),0,.7)
    # Extract the fine variation of the upper lid in shadow.
    texture=(np.clip((open_y[15:32]-dark)/(field+12),0,1)).std(0)
    return curve,np.stack([ink,present,texture])


def draw(src,x,y,shut,awake,side,motion,curve,ink):
    phase,top,base,path=motion
    arch=np.maximum(0,1-x*x)
    seam=np.interp(x,X[0],curve)
    upper=top*arch+path*seam
    lower=base*arch+phase*seam
    dy=y-upper
    up=seam+np.minimum(dy,0)*(2.32+seam)/(2.32+upper)
    low=seam+.34+np.maximum(0,y-lower)*(2.76-seam)/(3.1-lower)
    lid,ok=shut.sample(x,up)
    skin,ok2=shut.sample(x,low)
    globe,ok3=awake.sample(x,y)
    slit=smooth((lower-y+.1)/.36)*smooth((1.-abs(x))/.35)*smooth((lower-upper)/.42)
    globe*=np.expand_dims(.58+.42*smooth(dy/.57),1)
    bottom=skin+(globe-skin)*slit[:,None]
    out=lid+(bottom-lid)*smooth((dy+.1)/.35)[:,None]
    if phase==1:
        # Keep the current pose's radiance and grain at full closure.
        out=src.astype('f')
    # Taper toward the tear duct. Hair projects down and toward the temple.
    outward=1 if side else -1
    end=smooth((1+x*outward)/.59)
    ink,present,texture=ink
    density=np.interp(x,X[0],ink)
    present=np.interp(x,X[0],present)
    fiber=np.interp(x,X[0],texture)
    # Follow irregular groups of lashes, advected with the head.
    clusters=gray(awake.rgb)
    lowpass=blur(clusters,2.4)
    detail=(clusters-lowpass)/(12+lowpass)
    d=lookup(detail,60+48*x,23+13*x*x)
    dy=dy+.17*np.clip(d,-.42,.42)
    roots=(.17+.34*density+.22*fiber)*np.exp(-.5*((dy-.02)/(.087+.042*density))**2)
    bend=x-outward*.25*np.maximum(dy,0)
    strand=lookup(detail,60+48*bend,19+10*bend*bend+9*dy)
    tufts=np.clip(.33+.54*np.interp(bend,X[0],texture)-1.35*strand,0,.84)
    hairs=np.interp(bend,X[0],ink)*tufts*smooth((dy+.08)/.22)
    hairs*=1-smooth((dy-.12)/(.31+.32*end))
    shape=(.24+.76*end)*smooth((1.13-abs(x))/.47)*np.maximum(.16,1-1.42*present)
    shade=.115*np.exp(-.5*((dy-.02)/.36)**2)
    depth=(1-(1-roots)*(1-hairs)*(1-shade))*shape
    # Recess above the margin. Lighting comes from this frame's own skin.
    crease=y+.79*arch-.16*(1-arch)-.17*dy
    fold=.20*np.exp(-.5*(crease/.25)**2)*arch
    roll=.19*(1-smooth((crease+.65)/1.12))+.10*x*x
    grain=lookup(detail,60+48*x,10+8*y+13*x*x)
    cover=smooth(-dy/.29)*smooth((1.-abs(x))/.48)
    diffuse=1-(fold+roll-.24*np.clip(grain,-.29,.25))*cover*phase
    out=out*((1-depth)*diffuse)[:,None]
    # Keep the warm diffuse contribution in the penumbra.
    out[:,0]+=(depth*.13+.07*(1-diffuse))*src[:,0]
    area=smooth((1.17-abs(x))/.27)*smooth((1.99+y)/.55)*smooth((2.45-y)/.62)
    weight=area*np.minimum(np.minimum(ok,ok2),ok3)*smooth(phase/.38)
    return np.clip(np.rint(src+(out-src)*weight[:,None]),0,255).astype('uint8')


def contact(painter,k,rgb):
    rest,peak=painter.motion[k,:2]
    closed=painter.keys(int(peak))
    opened=painter.keys(int(rest))
    uv=full(painter.chart.sample(painter.rows[k])[...,:2])
    dst=rgb.copy()
    for side,eye in enumerate(painter.chart.rig['eyes']):
        x,y=local(uv,eye)
        ids=np.nonzero((abs(x)<1.17)&(y> -1.99)&(y<2.45))
        shut,awake=closed[side],opened[side]
        curve,ink=trace(shut,awake)
        dst[ids]=draw(rgb[ids],x[ids],y[ids],shut,awake,side,painter.motion[k,2:],curve,ink)
    return dst,int(np.count_nonzero(np.any(dst!=rgb,axis=-1)))
