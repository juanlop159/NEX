"""Verify the new full take independently of the render loop."""
from pathlib import Path
import argparse
import json

import numpy as np

from lumen_eyes import ROOT,audio,digest
from lumen_rgb import raw,receipt
from master import verify
from ocular import packets

if not __debug__:
    raise SystemExit('enable assertions')
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('scene',type=Path)
p.add_argument('output',type=Path)
p.add_argument('--pases',nargs=2,type=Path,metavar=('EYES','JAW'))
p.add_argument('--menton',type=Path)
args=p.parse_args()
scene=args.scene
combined=args.output/'final'
directed=receipt(combined)['identity']['directed']
if args.pases:
    assert directed and not args.menton
    eye,jaw=args.pases
else:
    eye=args.output/'ojos' if directed else scene
    jaw=args.menton or args.output/'menton'
paths=[scene/'turn',eye/'turn',scene/'scene/control',jaw,combined]
night,view,source,pose,final=docs=[receipt(p) for p in paths]
ref=final['identity']
assert ref['original']==digest(paths[2]/'result.json') and ref['eyes']==digest(paths[1]/'result.json')
assert ref['jaw']==digest(paths[3]/'result.json')
assert ref['script']==digest(ROOT/'actuar') and ref['version']=='nex-ensemble/1'
assert ref['compiler']==source['identity']['nex']
assert pose['identity']['role']==0 and pose['identity']['amount']==100
assert pose['identity']['source']==ref['original']
if directed:
    assert view['identity']['continuity']['parent']==digest(scene/'turn/result.json')
count=hits=changed=0
first=396
altered=[]
for k in range(280):
    t,r,c,j,f=[raw(p,d,k) for p,d in zip(paths,docs)]
    assert all(d['frames'][k]['role']==source['frames'][k]['role'] for d in docs)
    mask=(r!=t).any(-1)
    hits+=int(mask.sum())
    assert np.array_equal(f[mask],r[mask]),k
    move=(f!=r).any(-1)
    actual=(j!=c).any(-1)
    assert bool(move.any())==bool(actual.any()),k
    if move.any():
        assert source['frames'][k]['role']==0
        assert not (mask&move).any()
        first=min(first,int(np.where(move)[0].min()))
        count+=1
        changed+=int(move.sum())
        altered.append(k)
assert final['audit']['eye_px']==hits and final['audit']['changed']==altered
assert final['audit']['first_row']==first and final['audit']['unet']==0
assert count>0 and (hits>0)==directed
if ref['original']=='4422660b670c3410cbc0f11965b27f87545e242f7b99798dc606a4f048e0ba51':
    assert count==98 and first==254 and hits==(345268 if directed else 0)
for name,sha in source['audio']['stems'].items():
    assert all(d['audio']['stems'][name]==sha and digest(p/(name+'.wav'))==sha for d,p in zip(docs,paths))
movie=combined/'film.mp4'
assert final['exports']['film.mp4']==digest(movie)
assert packets(movie)==packets(eye/'kit/film.mp4')
assert audio(movie)==audio(eye/'kit/film.mp4')
master=combined/'master.mkv'
verified=verify(master,combined,final['frames'],combined/'resonance.wav')
assert final['master']==dict(verified,sha256=digest(master))
print(json.dumps(dict(frames=count,pixels=changed,eye_pixels=hits,first_row=first,audio_tracks=4,**verified),separators=(',',':')))
