"""Sample opaque, lit RGB from an original --cine render before plate compositing.

This test uses the verified TAESD decoder. It neither reads a proposed wide
shot nor infers missing foreground colours from the composited movie.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
import performance
from performance import digest,manifest,publish,require,rgb8
from backdrop import Backdrop


def checked(path,expected):
    require(path.is_file() and not path.is_symlink() and digest(path)==expected,
            'missing or changed '+str(path))
    return path


def replay(args,doc):
    # Only the copy sees an opaque mask. Both calls in the ordinary render
    # receive their real data, including fractional alpha for distant rain.
    compose,expose=Backdrop.compose,performance.expose
    samples=[]
    wet=0

    def capture(plate,linear,uv):
        foreground=linear.copy()
        mask=compose(plate,linear,uv)
        samples.append((foreground,mask==1))
        return mask

    def rain(linear,drops,energy,mask):
        nonlocal wet
        require(wet+1==len(samples),'rain and actor out of sync')
        expose(samples[wet][0],drops,energy,np.ones_like(mask))
        wet+=1
        return expose(linear,drops,energy,mask)

    with patch.object(Backdrop,'compose',capture), patch.object(performance,'expose',rain):
        performance.render(args,time.monotonic(),doc['programs'])
    require(len(samples)==len(args.preview) and wet==(len(samples) if doc['rain'] else 0),
            'missing layer or exposure')
    return samples


def reference(nex,night,take,out,frames,weights):
    require(frames and len(set(frames))==len(frames) and len(frames)<=24,'select distinct ticks')
    require(not out.is_symlink() and not out.exists() and
            all(not out.resolve().is_relative_to(p.resolve()) for p in (night,take,weights)),
            'use a new output outside the inputs')
    source=digest(night/'result.json')
    film=digest(take/'result.json')
    doc=manifest(take/'result.json')
    require(doc['version']=='nex-directed/1' and doc['preview'] is False and
            doc['source']==source and doc['programs']==performance.fingerprint(nex) and
            doc['volume'] and doc['iris'] and doc['eyelid'] and doc['reflections'],
            'expected a matching --cine film')
    require(len(doc['frames'])==doc['plan']['frames'] and
            0<=min(frames)<=max(frames)<len(doc['frames']),'invalid frame selection')
    actor=night/'assets/actor'
    receipt=manifest(checked(actor/'actor.json',doc['parent']))
    checked(actor/'subject.f32',receipt['sha256'])
    checked(actor/'subject.png',receipt['image_sha256'])
    checked(take/'film.mp4',doc['exports']['film.mp4'])
    checked(take/'cue.json',doc['cue'])
    for k in frames:
        checked(take/f'frame_{k:03d}.png',doc['frames'][k]['sha256'])

    # Keep the normal replay and its receipt for independent inspection.
    out.mkdir()
    normal=out/'replay'
    normal.mkdir()
    args=SimpleNamespace(nex=nex,source=night,out=normal,weights=weights,cache=None,
                         line=doc['plan']['line'],preview=frames,volumen=True,iris=True,
                         parpado=True,reflejos=True)
    samples=replay(args,doc)
    again=manifest(normal/'result.json')
    require(again['preview'] is True and not again['reused'],'unexpected cache or full render')
    for key in ('source','parent','stages','backend','programs','plan','timing','cue',
                'rain','side','alignment','iris','minimum_step'):
        require(again[key]==doc[key],'changed '+key)

    records=[]
    for k,row,(linear,opaque) in zip(frames,again['frames'],samples,strict=True):
        name=f'frame_{k:03d}.png'
        original=doc['frames'][k]
        require(row==original and row['tick']==k and
                again['volume']['maps'][str(k)]==doc['volume']['maps'][str(k)],
                'different replay '+name)
        checked(normal/name,original['sha256'])
        rgb=rgb8(np.maximum(linear,0)**(1/2.2))
        require(rgb.shape==(512,512,3) and rgb.dtype==np.uint8,'invalid RGB')
        with Image.open(checked(take/name,original['sha256']),formats=['PNG']) as im:
            require(im.size==(512,512) and im.mode=='RGB' and opaque.any() and
                    np.array_equal(rgb[opaque],np.asarray(im)[opaque]),'opaque mismatch '+name)
        Image.fromarray(rgb).save(out/name,compress_level=2)
        records.append(dict(tick=k,sha256=digest(out/name),original=original['sha256'],
                            opaque_pixels=int(opaque.sum())))
    checked(night/'result.json',source)
    checked(take/'result.json',film)
    checked(actor/'subject.png',receipt['image_sha256'])
    report=dict(version='nex-cloth-reference/1',source=source,film=film,parent=doc['parent'],
                portrait=receipt['image_sha256'],latent=receipt['sha256'],backend=doc['backend'],
                decoder=doc['programs']['decoder'],rain=doc['rain'],frames=records)
    publish(out/'result.json',report)
    return report


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ('nex','night','take','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--frames',type=runpy.run_path(str(ROOT/'dirige'))['indices'],required=True)
    parser.add_argument('--weights',type=Path,default=Path.home()/'nex-sd15-pesos')
    a=parser.parse_args()
    if not __debug__ or a.nex.is_symlink():
        parser.error('enable assertions and use a regular executable')
    print(json.dumps(reference(a.nex.resolve(),a.night.resolve(),a.take.resolve(),
                               a.out,a.frames,a.weights),separators=(',',':')))
