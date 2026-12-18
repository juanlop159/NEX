"""Restore local contrast on visible orbital and lip activations before TAESD refinement."""
import numpy as np
from articulation import interpolate
from surface import SurfaceGuide


def residual(features):
    # Separable 5-tap binomial. Bound new excursions to the local channel
    # range to avoid bright echoes at silhouettes and in flat regions.
    value = features
    for axis in (0,1):
        pads = [(0,0)]*3
        pads[axis] = (2,2)
        x = np.pad(value,pads,mode='edge').swapaxes(axis,0)
        value = ((x[:-4]+x[4:]+4*(x[1:-3]+x[3:-1])+6*x[2:-2])/16).swapaxes(axis,0)
    return features-value


class AcuityGuide(SurfaceGuide):
    def mix(self,field):
        if self.anchor is None:
            return super().mix(field)
        flow,_,_ = self.maps[self.index]
        features = super().mix(field)
        y,x = np.indices(field.shape[:2],dtype='f')
        mask = interpolate(flow[:,:,2:4],(x+.5)/2-.5,(y+.5)/2-.5)
        # Surface channel 3 localizes eye and lips. Channel 2 forbids
        # copying high frequencies through the occluding nose.
        alpha = self.strength*np.minimum(1,mask[:,:,1:2]*2)*mask[:,:,:1]
        delta = residual(features)
        limit = np.zeros_like(delta)
        for dim in (0,1):
            diff = np.abs(np.diff(features,axis=dim))
            a = [slice(None)]*3
            a[dim] = slice(1,None)
            b = [slice(None)]*3
            b[dim] = slice(None,-1)
            limit[tuple(a)] = np.maximum(limit[tuple(a)],diff)
            limit[tuple(b)] = np.maximum(limit[tuple(b)],diff)
        return features+alpha*np.clip(delta,-.5*limit,.5*limit)
