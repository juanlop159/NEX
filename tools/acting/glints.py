"""Aperture-clipped finite lights on the visible iris of the generated face."""
import numpy as np

from nocturne import full, sources, unit
from parallax import smooth


def glints(linear,uv,rig,style,row,signal,rays,vivid=False):
    # In the bright interval the compact highlight proved more legible.
    # Vary the corneal response in linear light before rain and quantization.
    from optics import lens
    if row[8]>=.86:
        return
    bright=float(smooth((signal[2]-.18)/.64))
    if bright>=1 and not (vivid and row[8]>0):
        lens(linear,uv,rig,style,[0,0],row,signal)
        return
    lateral(linear,uv,rig,style,row,signal,rays,bright,vivid)


def centres(signal,rays,bright):
    # Fade finite-distance parallax, not two already sampled eyes.
    # A source has one optical centre at every exposure, in iris radii.
    key,fill,_=sources(signal)
    half=unit(np.stack((key,fill))+np.array([0,0,1],dtype='f'))
    compact=1.43*half[:,:2]
    xy=rays[...,:2]+bright*(compact-rays[...,:2])
    return xy,half,key


def lateral(linear,uv,rig,style,row,signal,rays,bright=0.,vivid=False):
    if row[8]>=.86:
        return
    xy,half,key=centres(signal,rays,bright)
    lookup=full(uv)
    az,el=np.deg2rad(row[:2])
    pupil=signal[3]
    for side,(box,eye,packet) in enumerate(zip(rig['eyes'],style['eyes'],rays,strict=True)):
        x,y,r,h,roll=box
        ix,iy,radius=eye
        yy,xx=np.nonzero((abs(lookup[...,0]-x)<1.35*r)&(abs(lookup[...,1]-y)<1.25*r))
        X,Y=lookup[yy,xx].T
        c,s=np.cos(roll),np.sin(roll)
        u,v=(X-x)*c+(Y-y)*s,(Y-y)*c-(X-x)*s
        lid=h*np.maximum(0,1-(u/r)**2)
        top=-lid*(1-.21*row[5]-1.85*row[8])
        bottom=lid*(1-.47*row[5]-.08*row[6])
        # The moving lid already occludes the iris. Keep its exposed
        # texture until the aperture is narrow, fading to the same seam.
        close=(row[8]-.48)/.38 if vivid else row[8]/.86
        vis=smooth((v-top)/1.6)*smooth((bottom-v)/(2.45-.85*bright))*(1-smooth(close))
        du,dv=1.14*r*np.sin([az,el])
        dx,dy=c*du-s*dv,s*du+c*dv
        ax=(X-ix-dx)/(radius*np.cos(az))
        ay=(Y-iy-dy)/(radius*np.cos(el))
        rho=np.hypot(ax,ay)
        iris=smooth((1.09-rho)/.19)
        shade=.5+.5*smooth((v-top-.9)/5)
        before=linear[yy,xx]
        # Retain radial texture from the neural image and dim baked highlights.
        base=before*(1-(.66+.04*bright)*iris*smooth((before.min(axis=1)-.032)/.15))[:,None]
        base*=1-.35*(1-shade[:,None])
        tone=(.035+.080*smooth(.44+.48*ay-.19*signal[0]*ax))*(.59+.74*signal[2])
        rim=1-.62*np.exp(-((rho-.94)/.12)**2)
        tint=np.asarray(style['pigment'][:3],dtype='f')**2.2
        diffuse=tone*rim*shade
        if bright:
            # Increase radial detail as the pupil contracts. The bright
            # endpoint uses the same frequencies as the compact lens.
            d=np.clip((rho-pupil)/(1-pupil),0,1)
            ang=np.arctan2(ay,ax)
            phase=ang+.055*np.sin(4*ang+side*2)*d+.11*side
            grain=(.13*np.cos(12*phase+d*4)+.12*np.sin(18*phase-2*d)+
                   .08*np.sin(9*phase+2*d)*np.cos(d*8))
            ring=1-.67*np.exp(-((rho-.94)/.12)**2)
            lit=smooth(.48+.58*ay-.34*key[0]*ax)
            bright_tone=(.044+.086*lit)*(1+grain)*ring*(.54+.77*signal[2])*shade
            diffuse+=bright*(bright_tone-diffuse)
        base+=((.51+.04*bright)*iris)[:,None]*(diffuse[:,None]*tint-base)
        base+=(.94*smooth((pupil+.085-rho)/.17))[:,None]*(.0018-base)
        a,b=(X-ix-.36*dx)/radius,(Y-iy-.36*dy)/radius
        cap=smooth((1.22-np.hypot(a,b))/.25)
        # Resolve each emitter separately. Preserve a little area for a subpixel
        # light to avoid flicker when the highlight crosses a sample boundary.
        for j,(lateral_x,_,power,tilt) in enumerate(packet):
            px,py=xy[side,j]
            A,B=(a-px)*radius,(b-py)*radius
            if j==0:
                lamp=np.zeros_like(A)
                width=.082*tilt+bright*(.072*half[0,2]-.082*tilt)
                skew=.021*lateral_x+bright*(.019*half[0,0]-.021*lateral_x)
                for du in (-1,0,1):
                    for dv in (-1,0,1):
                        q=(A-radius*(width*du-(.018-.006*bright)*dv))/(.72-.17*bright)
                        t=(B-radius*((.048-.016*bright)*dv+skew*du))/(.62-.09*bright)
                        lamp+=(1-.26*du)*np.exp(-.5*(q*q+t*t))/9
                lamp+=.032*np.exp(-.5*((A/(.154*radius))**2+(B/(.12*radius))**2))
                flux=power*(1.11+.98*signal[2])
                flux+=bright*(.79+.88*signal[2]-flux)
                base+=(flux*cap*lamp)[:,None]*[1.,.86,.66]
            else:
                width=max(.49,.052*radius)
                width+=bright*(.047*radius-width)
                cold=np.exp(-.5*((A/width)**2+(B/(.131*radius))**2))
                flux=(1-bright)*power*np.array([.079,.128,.207])+bright*np.array([.054,.105,.171])
                base+=(cap*cold)[:,None]*flux
        # The tear meniscus gives the rounded lower boundary a subdued response.
        lower=np.exp(-.5*((v-bottom+1.8)/.63)**2)
        reflection=np.exp(-.5*((u/r-.39*signal[0])/.32)**2)
        base+=((1-bright)*.026*lower*reflection*(.5+signal[2]))[:,None]*[.87,.89,.94]
        base/=np.power(1+(base/.98)**4,.25)
        linear[yy,xx]=before+vis[:,None]*(base-before)
