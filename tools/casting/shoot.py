"""Render any subset of a take against a single deterministic performance clock."""
import numpy as np
from PIL import Image

from fit import NEURAL
from optics import lens
from articulation import interpolate
from attention import score
from camera import rigged_head, expose, shower
from depth_take import rgb8
from direction import phrase
from film import sound, write_movie
from nocturne import full, lighting, light_frame, corneas
from parallax import smooth
from portrait_cast import manifest
from portrait_take import decoder
from recast import matte
from render import digest
from worker import require


def timeline(a):
    spec = manifest(NEURAL/'performances/arrival.json')
    rows = score(a.nex, spec)
    n = len(rows)-1
    require(n==160 and spec['fps']==20, 'expected the 8 second score')
    signals = lighting(a.nex, rows, 20, a.side, a.turn)
    cue = dict(voice=a.voice, seed=a.seed, rail=0, rain=int(a.rain), notes=phrase(8),
               frames=n, fps=20, accent=int(signals[:-1,2].argmax()),
               pan=(signals[:-1,0]/1.4).tolist(), power=signals[:-1,2].tolist())
    return spec, rows, signals, cue


def render(a, production, target, clock, *, contour=None):
    from backdrop import Backdrop,layered
    backdrop=Backdrop(a.assets,production['fit']['rig'],contour) if layered(contour) else None
    timing, rows, signals, cue = clock
    require(timing['blinks']==production['pose']['peaks'], 'blink times')
    source, lids, rig, shift, parent, _ = target
    style = production['fit']['style']
    head, protect = rigged_head(rig, matte(a.nex, production['scene']))
    prepare, decode = decoder(a.weights/'taesd_decoder.safetensors', a.backend)
    field, closed = prepare(source), prepare(lids)
    n = cue['frames']
    drops = shower(a.nex,n,.36) if a.rain else None
    ticks = sorted(set(a.preview)) if a.preview else range(n)
    frames = []
    for k in ticks:
        s, row = signals[k], rows[k]
        uv, normal, step = head.project(s[4])
        rgb = decode(head.features(uv, row, field, closed))
        linear = light_frame(rgb, head, uv, normal, s)
        inside = interpolate(protect[...,None], (uv[...,0]-1)*.5, (uv[...,1]-1)*.5)
        face = full(inside)[...,0]
        shade = 1-smooth(linear.mean(axis=2)/.11)
        linear += np.clip(rgb,0,1)**2.2*(shade*face)[...,None]*np.array([.116,.089,.076],dtype='f')
        optics = corneas if a.baseline else lens
        optics(linear, uv, rig, style, shift, row, s)
        if backdrop is not None:
            face=backdrop.compose(linear,uv)
        if a.rain:
            expose(linear, drops[k], float(s[2]), face)
        require(np.isfinite(linear).all(), 'nonfinite lighting')
        path = a.out/f'frame_{k:03d}.png'
        Image.fromarray(rgb8(np.maximum(linear,0)**(1/2.2))).save(path,compress_level=2)
        frames.append(dict(tick=k, sha256=digest(path), step=step, signal=s.tolist(),
                           controls=row.tolist()))
    result = dict(parent=parent, timing=timing, frames=frames)
    if not a.preview:
        result['audio'] = sound(a,cue)
        result['exports'] = write_movie(a,n)
    return result
