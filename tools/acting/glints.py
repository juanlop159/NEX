"""Aperture-clipped finite lights on the visible iris of the generated face."""
import numpy as np

from nocturne import full
from parallax import smooth


def glints(linear,uv,rig,style,row,signal,rays):
    # In the bright interval the compact highlight proved more legible.
    # Vary the corneal response in linear light before rain and quantization.
    from optics import lens
    if row[8]>=.86:
        return
    bright=float(smooth((signal[2]-.18)/.64))
    if bright>=1:
        lens(linear,uv,rig,style,[0,0],row,signal)
        return
    compact=linear.copy() if bright else None
    lateral(linear,uv,rig,style,row,signal,rays)
    if bright:
        lens(compact,uv,rig,style,[0,0],row,signal)
        linear+=bright*(compact-linear)


def lateral(linear,uv,rig,style,row,signal,rays):
    if row[8]>=.86:
        return
    lookup=full(uv)
    az,el=np.deg2rad(row[:2])
    pupil=signal[3]
    for box,eye,packet in zip(rig['eyes'],style['eyes'],rays,strict=True):
        x,y,r,h,roll=box
        ix,iy,radius=eye
        yy,xx=np.nonzero((abs(lookup[...,0]-x)<1.35*r)&(abs(lookup[...,1]-y)<1.25*r))
        X,Y=lookup[yy,xx].T
        c,s=np.cos(roll),np.sin(roll)
        u,v=(X-x)*c+(Y-y)*s,(Y-y)*c-(X-x)*s
        lid=h*np.maximum(0,1-(u/r)**2)
        top=-lid*(1-.21*row[5]-1.85*row[8])
        bottom=lid*(1-.47*row[5]-.08*row[6])
        vis=smooth((v-top)/1.6)*smooth((bottom-v)/2.45)*(1-smooth(row[8]/.86))
        du,dv=1.14*r*np.sin([az,el])
        dx,dy=c*du-s*dv,s*du+c*dv
        ax=(X-ix-dx)/(radius*np.cos(az))
        ay=(Y-iy-dy)/(radius*np.cos(el))
        rho=np.hypot(ax,ay)
        iris=smooth((1.09-rho)/.19)
        shade=.5+.5*smooth((v-top-.9)/5)
        before=linear[yy,xx]
        # Retain radial texture from the neural image and dim baked highlights.
        base=before*(1-.66*iris*smooth((before.min(axis=1)-.032)/.15))[:,None]
        base*=1-.35*(1-shade[:,None])
        tone=(.035+.080*smooth(.44+.48*ay-.19*signal[0]*ax))*(.59+.74*signal[2])
        rim=1-.62*np.exp(-((rho-.94)/.12)**2)
        tint=np.asarray(style['pigment'][:3],dtype='f')**2.2
        base+=(.51*iris)[:,None]*((tone*rim*shade)[:,None]*tint-base)
        base+=(.94*smooth((pupil+.085-rho)/.17))[:,None]*(.0018-base)
        a,b=(X-ix-.36*dx)/radius,(Y-iy-.36*dy)/radius
        cap=smooth((1.22-np.hypot(a,b))/.25)
        # Resolve each emitter separately. Preserve a little area for a subpixel
        # light to avoid flicker when the highlight crosses a sample boundary.
        for j,(px,py,power,tilt) in enumerate(packet):
            A,B=(a-px)*radius,(b-py)*radius
            if j==0:
                lamp=np.zeros_like(A)
                for du in (-1,0,1):
                    for dv in (-1,0,1):
                        q=(A-radius*(.082*du*tilt-.018*dv))/.72
                        t=(B-radius*(.048*dv+.021*du*px))/.62
                        lamp+=(1-.26*du)*np.exp(-.5*(q*q+t*t))/9
                lamp+=.032*np.exp(-.5*((A/(.154*radius))**2+(B/(.12*radius))**2))
                intensity=lamp*(1.11+.98*signal[2])
                colour=[1.,.86,.66]
            else:
                intensity=np.exp(-.5*((A/max(.49,.052*radius))**2+(B/(.131*radius))**2))
                colour=[.079,.128,.207]
            base+=(power*cap*intensity)[:,None]*colour
        # The tear meniscus gives the rounded lower boundary a subdued response.
        lower=np.exp(-.5*((v-bottom+1.8)/.63)**2)
        reflection=np.exp(-.5*((u/r-.39*signal[0])/.32)**2)
        base+=(.026*lower*reflection*(.5+signal[2]))[:,None]*[.87,.89,.94]
        base/=np.power(1+(base/.98)**4,.25)
        linear[yy,xx]=before+vis[:,None]*(base-before)
