"""Audit paired --fibra movies and optional pre-composite actor samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from acting_movie import ROOT,read,sha
from acting_wide_border import SIZE,stamp
from acting_fiber_identity import difference as check_hair
from acting_wide_export import audit as export_audit
from acting_wide_identity import pixels,projected
from performance import compile_take,fingerprint,identity,matte,rigged_head
from backdrop import Backdrop
from registration import register
from transport import Volume,response
from nocturne import full
import wide_export

LIMIT=512*512//32
SQUARE=(512,512)


def difference(original,old,new,shift,k,lookup,alpha,rig,eyes,plain=None):
    """Use the original silhouette at the actual inverse projection, including cropped banks."""
    yy,screen=np.nonzero(np.any(old!=new,axis=2))
    assert len(screen)<=LIMIT,('excessive area',k,len(screen))
    xx=screen-shift
    assert ((0<=xx)&(xx<512)).all(),('outside portrait',k)
    opacity=cv2.remap(alpha,lookup-.5,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    assert (opacity[yy,xx]<1).all(),('opaque actor',k)
    left,right=rig['eyes']
    distance=right[0]-left[0]
    cutoff=rig['mouth'][1]+1.20*distance
    assert distance>0 and (lookup[yy,xx,1]>cutoff).all(),('above garment',k)
    solid=opacity>=.96
    lo=solid.argmax(axis=1)
    hi=511-solid[:,::-1].argmax(axis=1)
    assert (solid.any(axis=1)[yy] & (lo[yy]<xx) & (xx<hi[yy])).all(),('unanchored',k)

    # Establish identity against the square movie, not just between the two wides.
    source=np.s_[:SIZE[1],max(-shift,0):min(512,SIZE[0]-shift)]
    view=np.s_[:,max(shift,0):min(shift+512,SIZE[0])]
    opaque=opacity[source]==1
    if plain is None:
        plain=old
    assert np.array_equal(original[source][opaque],plain[view][opaque]),('wrong baseline',k)
    check_hair(plain,old,shift,k,lookup,alpha,eyes,rig['mouth'])
    counts=[]
    for i,zone in enumerate(projected(lookup,eyes,rig['mouth'])):
        area=int(zone.sum())
        assert area>0 and area==zone[source].sum() and opaque[zone[source]].all(),('exposed feature',k,i)
        counts.append(area)
    return yy,xx,counts+[int(opaque.sum())],int((opacity==1).sum())


def error(old,new,truth,y,x,shift,k):
    assert len(y)
    target=truth[y,x].astype(np.int16)
    before,after=[int(np.abs(frame[y,x+shift]-target).sum()) for frame in (old,new)]
    assert after<before,('no improvement',k,before,after)
    return before,after


def references(folder,night,src,recipe):
    if folder is None:
        return {}
    doc=read(folder/'result.json')
    actor=night/'assets/actor'
    assert doc['version']=='nex-cloth-reference/1' and doc['source']==recipe['source']
    assert doc['film']==recipe['film'] and doc['parent']==src['parent']==sha(actor/'actor.json')
    assert doc['portrait']==sha(actor/'subject.png') and doc['latent']==sha(actor/'subject.f32')
    assert doc['decoder']==src['programs']['decoder'] and doc['backend']==src['backend']
    assert doc['rain'] is src['rain'] and 1<=len(doc['frames'])<=24
    replay=read(folder/'replay/result.json')
    assert replay['preview'] is True and not replay['reused']
    for key in ('source','programs','stages','parent','backend','plan','timing','cue','rain','side','iris'):
        assert replay[key]==src[key],('wrong reference',key)
    result={}
    for f,row in zip(doc['frames'],replay['frames'],strict=True):
        k=f['tick']
        assert type(k) is int and k not in result and 0<=k<len(src['frames'])
        assert row==src['frames'][k] and f['original']==row['sha256']
        assert sha(folder/'replay'/f'frame_{k:03d}.png')==f['original']
        result[k]=f
    return result


def manifests(exe,night,take,src,control,variant):
    recipe=control['request']
    tag=variant['request']['cloth']
    assert recipe['version']=='nex-wide-plan/1' and recipe['borde'] is False and recipe['cloth'] is None
    assert variant['request']==dict(recipe,cloth=tag)
    assert set(tag)=={'version','full','pixels','sha256'} and tag['version']=='nex-cloth/1'
    assert type(tag['pixels']) is type(tag['full']) is int and 0<=tag['full']<=tag['pixels']<=LIMIT
    fiber=recipe['fiber']
    assert fiber['version']=='nex-fiber/1' and 0<=fiber['pixels']<=512*512//14
    for charge in (tag,fiber):
        assert len(charge['sha256'])==64 and len(bytes.fromhex(charge['sha256']))==32
    camera=recipe['camera']
    assert type(camera['x']) is int and camera['x'] in (-64,-32,0,384,416,448)
    if recipe['clock'] is not None:
        dial=recipe['clock']
        assert dial['version']=='nex-dial/1' and 0<=dial['start']<86400
        screen=np.array(dial['plate'])*(camera['span']/512)+[camera['left'],-camera['top'],0]
        assert np.allclose(screen,dial['screen'],rtol=0,atol=.001)
    assert recipe['source']==src['source']==sha(night/'result.json')
    assert recipe['film']==sha(take/'result.json') and recipe['unet']==0
    assert recipe['fps']==20 and tuple(recipe['size'])==SIZE
    assert recipe['programs']['renderer']==src['programs']==fingerprint(exe)
    assert recipe['programs']['dial_font']==sha(ROOT/'art/sketch/font.nex')
    tools=recipe['programs']['tools']
    assert {'plano','entrega','panorama.nex','panorama.py','wide_export.py',
            'fiber.nex','fiber.py','dial.nex','dial.py','cloth.py','cloth.nex'}<=tools.keys()
    for name,digest in tools.items():
        assert Path(name).name==name
        assert sha((ROOT if name in ('plano','entrega') else ROOT/'tools/acting')/name)==digest
    n=recipe['frames']
    assert n in (160,280) and n==src['plan']['frames']==len(src['frames'])
    assert src['version']=='nex-directed/1' and src['preview'] is False
    assert src['eyelid'] and src['reflections'] and src['volume'] and src['iris']
    assert sha(take/'film.mp4')==src['exports']['film.mp4'] and sha(take/'cue.json')==src['cue']
    for stem in ('resonance','accent','air','music'):
        assert sha(take/(stem+'.wav'))==src['audio']['stems'][stem]
    for doc in (control,variant):
        assert doc['version']=='nex-panorama/1' and doc['unet']==0 and doc['preview'] is False
        assert doc['camera']==camera and len(doc['frames'])==n
        reused=doc['reused']
        assert len(set(reused))==len(reused) and all(type(k) is int and 0<=k<n for k in reused)
    return tag


def audit(exe,night,take,plain,base,wide,reference=None):
    src,control,variant=[read(folder/'result.json') for folder in (take,base,wide)]
    tag=manifests(exe,night,take,src,control,variant)
    recipe=control['request']
    normal=read(plain/'result.json')
    assert normal['request']==dict(recipe,fiber=None)
    assert normal['camera']==recipe['camera'] and not normal['preview']
    assert normal['version']=='nex-panorama/1' and normal['unet']==0
    assert len(normal['frames'])==recipe['frames']
    expected=stamp(normal['request'])
    refs=references(reference,night,src,recipe)
    meta,stages,face,alignment,scene,target=identity(SimpleNamespace(nex=exe,source=night))
    assert meta['contour']['applied'] and src['stages']==stages and src['alignment']==alignment
    assert all(src[key]==meta[key] for key in ('parent','rain','side')) and src['backend']==target[-1]
    rig=target[2]
    actor=night/'assets/actor/subject.png'
    _,_,iris=register(exe,actor,rig,face['style'],alignment)
    assert src['iris']==iris and len(iris['apertures'])==2
    plan,timing,controls,signals,cue=compile_take(exe,src['plan']['line'],meta['side'],meta['seed'],meta['rain'])
    assert plan==src['plan'] and timing==src['timing'] and cue==read(take/'cue.json')
    head,protect=rigged_head(rig,matte(exe,scene))
    model=Volume(head,protect,actor)
    lag=response(exe,signals[:,4])[:-1]
    maps=src['volume']['maps']
    assert dict(model.audit(signals[:-1,4],lag),maps=maps)==src['volume']
    alpha=Backdrop(night/'assets',face['rig'],meta['contour']).alpha
    shift=recipe['camera']['x']
    first,second=stamp(recipe),stamp(variant['request'])
    counts=[]
    support=np.zeros(4,dtype=np.int64)
    samples=[]
    total=before=after=0
    for k,(a,b,f) in enumerate(zip(control['frames'],variant['frames'],src['frames'],strict=True)):
        assert all(type(row['tick']) is int and row['tick']==k for row in (a,b,f))
        assert f['signal']==signals[k].tolist() and f['controls']==controls[k].tolist()
        assert a['input']==b['input']==f['sha256']
        assert a['camera']==first and b['camera']==second
        assert a['visibility']['before']==b['visibility']['before']
        original=pixels(take,f,SQUARE)
        old,new=pixels(base,a,SIZE),pixels(wide,b,SIZE)
        uv,_,step=model.project(signals[k,4],lag[k])
        assert step==f['step'] and step>.12 and hashlib.sha256(uv.tobytes()).hexdigest()==maps[str(k)]
        raw=normal['frames'][k]
        assert raw['camera']==expected and raw['tick']==k and raw['input']==f['sha256']
        clean=pixels(plain,raw,SIZE)
        y,x,areas,opaque=difference(original,old,new,shift,k,full(uv),alpha,rig,iris['apertures'],clean)
        support+=areas
        counts.append(len(y))
        if k in refs:
            truth=pixels(reference,refs[k],SQUARE)
            assert refs[k]['opaque_pixels']==opaque
            sample=dict(tick=k,pixels=len(y),mae_before=None,mae_after=None)
            if len(y):
                u,v=error(old,new,truth,y,x,shift,k)
                sample.update(mae_before=u/(3*len(y)),mae_after=v/(3*len(y)))
                total+=len(y)
                before+=u
                after+=v
            samples.append(sample)
    if not tag['pixels']:
        assert not any(counts),'empty repair changed a frame'
    n=plan['frames']
    for folder,doc in ((plain,normal),(base,control),(wide,variant)):
        assert doc['export']==export_audit(folder,take/'film.mp4',n)
    left,right,mouth,opaque=support.tolist()
    return dict(frames=n,changed_frames=n-counts.count(0),changed_pixels=sum(counts),
                peak_pixels=max(counts),peak_limit=LIMIT,empty=not any(counts),outside=0,
                eyes=[left,right],mouth=mouth,opaque=opaque,aac_packets=variant['export']['packets'],
                reference=samples,reference_pixels=total,mae_before=before/(3*total) if total else None,
                mae_after=after/(3*total) if total else None)


def self_test():
    old=np.zeros((SIZE[1],SIZE[0],3),np.uint8)
    new=old.copy()
    original=old[:,:512]
    lookup=np.indices(SQUARE,dtype='f')[::-1].transpose(1,2,0)+.5
    eyes=[(200.5,180.5,20,6,0),(300.5,180.5,20,6,0)]
    rig=dict(eyes=eyes,mouth=(250.5,260.5,38,0))
    alpha=np.ones(SQUARE,'f')
    alpha[381,95:105]=0
    alpha[381,94]=alpha[381,105]=.96
    alpha[380,100]=.5
    alpha[400,:20]=alpha[400,480:]=0
    alpha[401]=0
    # Inverse projection takes this low screen pixel back to the face.
    lookup[411,99]=[90.5,186.5]
    alpha[186,90]=0
    refusals=[]

    def check():
        return difference(original,old,new,shift,0,lookup,alpha,rig,eyes)

    def reject(reason,fn):
        try:
            fn()
        except AssertionError as exc:
            assert exc.args[0][0]==reason,str(exc)
            refusals.append(reason)
        else:
            raise AssertionError('accepted '+reason)

    for shift in (-64,384):
        assert not len(check()[0])
        new[381,100+shift,0]=255
        y,x,_,_=check()
        assert x.tolist()==[100] and y.tolist()==[381]
        truth=np.zeros((512,512,3),np.uint8)
        truth[381,100,0]=255
        assert error(old,new,truth,y,x,shift,0)==(255,0)
        truth.fill(0)
        reject('no improvement',lambda: error(old,new,truth,y,x,shift,0))
        new.fill(0)

    for reason,y,x in [('outside portrait',381,-1),('above garment',380,100),
                       ('above garment',411,99),('opaque actor',381,200),
                       ('unanchored',400,19),('unanchored',400,480),('unanchored',401,100)]:
        new[y,x+shift,2]=1
        reject(reason,check)
        new.fill(0)
    new[...,1].flat[:LIMIT+1]=1
    reject('excessive area',check)
    # Exercise the real export guard without encoding or decoding anything.
    # A different AAC packet or a shifted clock must fail before decoding.
    packet=dict(pts=0,duration=1024,data_hash='abc')
    for name,changed in [('AAC payload',dict(packet,data_hash='abd')),('AAC clock',dict(packet,pts=1))]:
        with patch.object(wide_export,'frames',return_value=[]), \
             patch.object(wide_export,'packets',side_effect=[({},[packet]),({},[changed])]):
            try:
                export_audit(Path('.'),Path('source.mp4'),160)
            except ValueError as exc:
                assert str(exc)=='different AAC or timing'
                refusals.append(name)
            else:
                raise AssertionError('accepted '+name)
    return dict(allowed=2,empty=True,refusals=refusals)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    if sys.argv[1:]==['--self-test']:
        result=self_test()
    else:
        parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
        for name in ('exe','night','take','plain','base','wide'):
            parser.add_argument(name,type=Path)
        parser.add_argument('--reference',type=Path)
        args=parser.parse_args()
        result=audit(*(v.resolve() if v is not None else None for v in vars(args).values()))
    print(json.dumps(result,separators=(',',':'),allow_nan=False))
