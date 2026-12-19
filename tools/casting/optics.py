"""Shade two partial corneas under a moving lamp and a cool window."""
import numpy as np
from nocturne import full, unit, sources as lights
from parallax import smooth

def lens(linear,uv,rig,style,shift,row,signal):
    if row[8]>=.86:
        return []
    key,fill,beam=lights(signal)
    lookup=full(uv)
    half=unit(key+np.array([0,0,1],dtype='f'))
    window=unit(fill+np.array([0,0,1],dtype='f'))
    # Integrate the warm area source at nine offsets across a tilted aperture.
    pupil=signal[3]
    for side,((x,y,r,h,roll),eye) in enumerate(zip(rig['eyes'],style['eyes'])):
        yy,xx=np.nonzero((abs(lookup[...,0]-x)<1.3*r)&(abs(lookup[...,1]-y)<1.2*r))
        X,Y=lookup[yy,xx].T
        c,s=np.cos(roll),np.sin(roll)
        u,v=(X-x)*c+(Y-y)*s,(Y-y)*c-(X-x)*s
        opening=h*np.maximum(0,1-(u/r)**2)
        top=-opening*(1-.21*row[5]-1.85*row[8])
        bottom=opening*(1-.47*row[5]-.08*row[6])
        vis=smooth((v-top)/1.6)*smooth((bottom-v)/1.6)*(1-smooth(row[8]/.86))
        ix,iy=np.array(eye[:2])+shift
        radius=eye[2]
        az,el=np.deg2rad(row[:2])
        du,dv=1.14*r*np.sin([az,el])
        dx,dy=c*du-s*dv,s*du+c*dv
        ax=(X-ix-dx)/(radius*np.cos(az))
        ay=(Y-iy-dy)/(radius*np.cos(el))
        rho=np.hypot(ax,ay)
        ang=np.arctan2(ay,ax)
        iris=smooth((1.09-rho)/.19)
        # Stretch radial detail around the moving pupil. Keep frequencies
        # below the image sampling limit in the middle of the disc.
        d=np.clip((rho-pupil)/(1-pupil),0,1)
        phase=ang+.055*np.sin(4*ang+side*2)*d+.11*side
        grain=(.13*np.cos(12*phase+d*4)+.12*np.sin(18*phase-2*d)+
               .08*np.sin(9*phase+2*d)*np.cos(d*8))
        ring=1-.67*np.exp(-((rho-.94)/.12)**2)
        shadow=.50+.50*smooth((v-top-.9)/5)
        lit=smooth(.48+.58*ay-.34*key[0]*ax)
        tone=(.044+.086*lit)*(1+grain)*ring*(.54+.77*beam)*shadow
        pigment=tone[:,None]*np.array(style['pigment'][:3],dtype='f')**2.2
        before=linear[yy,xx]
        # Preserve neural iris detail but suppress baked pinpoints from
        # the original environment and soften direct light under the lashes.
        base=before*(1-.70*iris*smooth((before.min(axis=1)-.032)/.15))[:,None]
        base*=1-.35*(1-shadow[:,None])
        base+=(.55*iris)[:,None]*(pigment-base)
        base+=(.94*smooth((pupil+.085-rho)/.17))[:,None]*(.0018-base)
        a=(X-ix-.36*dx)/radius
        b=(Y-iy-.36*dy)/radius
        # Two finite emitters, clipped by the eyelids and corneal cap.
        A=a-1.43*half[0]
        B=b-1.43*half[1]
        field=0
        for j in (-1,0,1):
            for i in (-1,0,1):
                # Lamp foreshortening and a diagonal edge.
                U=(A-.072*i*half[2]+.012*j)*radius/.55
                V=(B-.032*j-.019*i*half[0])*radius/.53
                field+=(1-.26*i)*np.exp(-.5*(U*U+V*V))/9
        soft=np.exp(-.5*((A/.154)**2+(B/.12)**2))
        cold=np.exp(-.5*(((a-1.43*window[0])/.047)**2+((b-1.43*window[1])/.131)**2))
        visibility=smooth((1.22-np.hypot(a,b))/.25)
        base+=((field+.032*soft)*(.79+.88*beam)*visibility)[:,None]*[1,.86,.66]
        base+=(cold*visibility)[:,None]*[.054,.105,.171]
        # A smooth shoulder at highlights. Only inside the aperture.
        base=base/np.power(1+(base/.98)**4,.25)
        linear[yy,xx]=before+vis[:,None]*(base-before)
    return []
