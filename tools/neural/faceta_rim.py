"""Experimental, static-camera correction for a neutral secondary contour."""
import subprocess

import numpy as np
from PIL import Image

from render import HERE, vector


class Rim:
    def __init__(self, nex, tmp, eye, bank, initial):
        if initial.shape != (512,512,3) or initial.dtype != np.uint8:
            raise ValueError('invalid reference frame')
        with Image.open(bank/'component.png') as im:
            if im.mode != 'L' or im.size != (512, 512):
                raise ValueError('expected 512px component mask')
            mask = np.asarray(im) > 127
        cx, cy, d = eye
        if not (32 <= d <= 192 and 0 <= cx < 512 and 0 <= cy < 512):
            raise ValueError('invalid eye geometry')
        rows = np.arange(max(0, round(cy-.48*d)), min(512, round(cy+.84*d)))
        border, outer = round(.19*d), round(.47*d)
        steps = np.arange(-border, outer+1)
        self.report = {}
        self.maps = []
        for side, label in ((-1,'left'), (1,'right')):
            edges = (511-mask[rows, ::-1].argmax(axis=1) if side == 1
                     else mask[rows].argmax(axis=1))
            reach = side*(edges-cx)
            x = edges[:,None]+side*steps
            # The entire reflected source has to exist, including its far end.
            far = edges+side*(2*round(.19*d)+border)
            valid = (mask[rows].any(axis=1) & (far >= 0) & (far < 512) &
                     (reach > .95*d) & (reach < 2*d) &
                     (x.min(axis=1) >= 0) & (x.max(axis=1) < 512))
            if valid.sum() < .38*d:
                self.report[label] = {'active': False, 'reason': 'insufficient mask support'}
                continue
            strip = initial[rows[:,None], x.clip(0,511)]
            strip[~valid] = 0
            strip.tofile(tmp/'rim.rgb')
            args = [nex.resolve(), 'run', HERE/'faceta_rim.nex', str(d),
                    str(len(rows)), str(len(steps)), str(border)]
            lines = subprocess.check_output(args, cwd=tmp, timeout=30).splitlines()
            first, last, count, hits = map(int, vector(lines[0],4))
            weights = np.array([vector(line,len(steps)) for line in lines[1:]])
            if (weights.shape != x.shape or weights.min() < 0 or weights.max() > 1):
                raise ValueError('bad rim weight table')
            j, k = np.nonzero((weights>0) & valid[:,None])
            self.report[label] = {'active': bool(j.size), 'pixels': int(j.size),
                                  'neutral_rows': count, 'contrast_rows': hits}
            if j.size:
                self.report[label]['arc'] = [int(rows[first]), int(rows[last])]
                # Reflect horizontally from beyond the entire band. The original
                # plate is sampled on each frame, never the previous correction.
                src = edges[j]+side*(2*round(.19*d)-steps[k])
                if src.min()<0 or src.max()>=512:
                    raise ValueError('rim source outside plate')
                self.maps.append((rows[j], x[j,k], src, weights[j,k,None],
                                  strip[j,k].astype(float)))

    def apply(self, pixels, angle):
        if not np.isfinite(angle) or pixels.shape != (512,512,3) or pixels.dtype != np.uint8:
            raise ValueError('invalid frame')
        result = pixels.copy()
        for y, x, src, weights, ref in self.maps:
            rgb = pixels[y,x].astype(float)
            # Reject newly occupied pixels continuously as a turn exposes skin.
            change = np.abs(rgb-ref).max(axis=1,keepdims=True)
            stable = np.clip((32-change)/18,0,1)
            warm = np.clip((rgb[:,0:1]-rgb[:,2:3]-18)/8,0,1)
            alpha = weights*stable*(1-warm)
            result[y,x] = np.rint(rgb+alpha*(pixels[y,src]-rgb)).astype(np.uint8)
        return result
