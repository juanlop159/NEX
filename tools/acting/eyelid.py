"""Match the neural eyelid seam to the iris aperture during a partial blink."""
import numpy as np

from articulation import interpolate
from attention import coordinates
from parallax import smooth


def partial(blink):
    return bool(.10<blink<.86)


def aligned_features(head,uv,row,field,closed):
    # Keep exactly the established open and closed states. The two shoulders
    # soften the handoff if a different performance samples a denser clock.
    blink=row[8]
    if not partial(blink):
        return head.features(uv,row,field,closed)
    weight=float(smooth((blink-.10)/.25)*smooth((.86-blink)/.20))
    x,y=np.moveaxis(uv,-1,0)
    X,Y,U,V,gate=coordinates(x,y,head.rig,row)
    for cx,cy,radius,h,roll in head.rig['eyes']:
        c,s=np.cos(roll),np.sin(roll)
        u,v=((x-cx)*c+(y-cy)*s)/radius,(y-cy)*c-(x-cx)*s
        # Same upper edge as glints.lateral, in the unprojected head frame.
        lid=h*np.maximum(0,1-u*u)
        edge=-lid*(1-.21*row[5]-1.85*blink)
        ellipse=smooth((1.48-(u/1.17)**2-(v/(2.15*h))**2)/.61)
        alpha=ellipse*smooth((edge+.34*h-v)/(.7*h))*smooth(blink/.37)
        # A newly exposed feature must sample the moving closed state even
        # where the previous gate was zero and had no sampling coordinates.
        travel=(1-blink)*2.1*h*np.maximum(0,1-(u/1.04)**2)
        drop=travel*smooth((v+2.2*h)/(1.7*h))
        local=(np.abs(u)<1.4)&(np.abs(v)<3*h)
        gate[local]=(1-weight)*gate[local]+weight*alpha[local]
        U[local]=(x-drop*s)[local]
        V[local]=(y+drop*c)[local]
    live=interpolate(field,(X-1)*.5,(Y-1)*.5)
    use=gate>0
    shut=interpolate(closed,(U[use]-1)*.5,(V[use]-1)*.5)
    live[use]+=gate[use,None]*(shut-live[use])
    return live
