"""Decoder constraints for the ear, hanging detail and disappearing eye of an outward turn."""
import numpy as np

from acuity import AcuityGuide
from articulation import interpolate
from surface import cubic
from worker import require


def validate(job):
    p = job['pin']
    require('acuity' in job and type(p) is dict and set(p)=={'ear','rim'},
            'pins require a guided, single-source surface')
    for strength in p.values():
        require(type(strength) in (float,int) and 0<=strength<=1,'pin strength outside 0..1')


def smooth(x):
    t = np.clip(x,0,1)
    return t*t*(3-2*t)


class PinnedGuide(AcuityGuide):
    def configure(self,job,track):
        # Keep only the diffusion-time maps. No decoder fields cross takes.
        self.index = 0
        self.anchor = self.last = None
        self.pins = job['pin']
        self.weight = job['head']['features']
        self.strength = job['acuity']
        self.start = job['head']['start']
        self.end = job['head']['finish'][3]
        self.track = track

    def mix(self,field):
        if self.anchor is None:
            return super().mix(field)
        flow,_,_ = self.maps[self.index]
        current = super().mix(field)
        if not any(self.pins.values()):
            return current
        cx,cy,scale,start = self.start
        t = self.track[self.index]
        sign = -np.sign(start)
        turn = t*abs(self.end-start)/45
        y,x = np.indices(field.shape[:2],dtype='f')
        u,v = sign*(2*x+1-cx)/scale,(2*y+1-cy)/scale
        if self.pins['ear']:
            # The ear translates with the skull. A hanging object follows
            # its attachment without the cheek's horizontal compression.
            drift = .115*turn
            local = u+drift
            ear = ((local-.57)/.32)**2+((v-.46)/.53)**2
            lobe = ((local-.46)/.23)**2+((v-1.03)/.36)**2
            mask = self.pins['ear']*smooth((1.45-np.minimum(ear,lobe))/.92)
            source = cubic(self.anchor,x+sign*drift*scale/2)
            current += mask[...,None]*(source-current)
        if self.pins['rim']:
            # The geometric mask identifies the hidden eyelid. Only use
            # external context on the far (background) side of the ridge.
            f = interpolate(flow,(x+.5)/2-.5,(y+.5)/2-.5)
            covered = np.maximum(f[:,:,4],interpolate(flow[:,:,4:5],
                             (x+.5)/2-.5+sign*scale*.07/4,(y+.5)/2-.5)[:,:,0])
            alpha = self.pins['rim']*smooth(covered*1.6)*smooth((.35-f[:,:,2])/.35)
            outside = interpolate(self.anchor,x-sign*scale*.27/2,y)
            current += alpha[...,None]*(outside-current)
        return current
