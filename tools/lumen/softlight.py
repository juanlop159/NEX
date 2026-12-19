"""Optional second pass on a completed Lumen film. No model calls."""
import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from chart import Chart,control,digest,full,m,require,smooth
from finish import export,sources,validate
from light import Y,aperture,blur,gray,key,path_for,sample,solve,boxes,tint_for
import prism_lids


def programs():
    return dict(**sources(),softlight=digest(Path(__file__)),
                eyelid=digest(Path(prism_lids.__file__)))


def materials(nex,chart):
    rgb,stamp=tint_for(nex,chart)
    args=SimpleNamespace(backend=chart.identity['backend'],nex=nex)
    source=dict(key(args,chart.spec['role'],chart.info),nex=chart.identity['nex'])
    path=path_for(chart.cache,source)
    require(digest(path/'surface.json')==stamp,'changed material')
    file=path/'surface.png'
    raw,_,_,mouth=solve(nex,file,boxes(file))
    rig=chart.rig
    base=np.float32([e[:2] for e in rig['eyes']]+[rig['mouth'][:2]])
    learned=np.float32([raw[:2],raw[2:4],mouth[:2]])
    affine=cv2.getAffineTransform(base,learned).astype('f')
    require(np.isfinite(affine).all() and np.linalg.det(affine[:,:2])>0,'degenerate registration')
    spec=dict(prism_lids.recipe(args,chart.info,stamp),nex=chart.identity['nex'])
    folder=prism_lids.paths(chart.cache,spec)
    pose=folder/'closed.json'
    require(not folder.is_symlink() and not pose.is_symlink(),'linked lid')
    doc=m.manifest(pose)
    require(doc['identity']==spec and doc['unet']==prism_lids.STEPS,'wrong lid key')
    with Image.open(validate(folder/'closed.png',doc['png'])) as image:
        require(image.mode=='RGB' and image.size==(512,512),'lid image')
        closed=np.asarray(image,dtype='f')
    # Factor out broad illumination before using the closed material.
    lid=closed/np.maximum(blur(gray(closed),10)[...,None],22)
    luma=gray(rgb)
    radiance=np.log(24+luma)
    chroma=blur(rgb-luma[...,None],3.2)
    surface=np.stack([radiance-blur(radiance,10),chroma[...,0],chroma[...,2]],-1)
    return affine,surface,lid,dict(material=stamp,closed=digest(pose))


def restore(nex,root,data,field,rig,affine):
    u,v,x,y,_,skin,dark=field.transpose(2,0,1)
    stop=aperture(u,v,rig)
    a,b=affine@np.stack([x.ravel(),y.ravel(),np.ones(x.size,'f')])
    left,right=rig['eyes']
    dx,dy=right[0]-left[0],right[1]-left[1]
    d=dx*dx+dy*dy
    px,py=u-.5*(left[0]+right[0]),v-.5*(left[1]+right[1])
    r=(dx*px+dy*py)/d
    t=(dx*py-dy*px)/d
    # Two overlapping supports keep hair out of the jaw projection.
    oval=smooth((1.23-np.hypot(1.17*r,(t-.34)*.74))/.21)
    oval=np.maximum(oval,smooth((1.10-np.hypot(r*1.35,(t-1.16)*1.62))/.19))
    mask=oval*smooth((skin-.09)/.40)*(1-stop)
    mx,my,width,theta=rig['mouth']
    near=np.hypot(((u-mx)*np.cos(theta)+(v-my)*np.sin(theta))/width,
                  ((v-my)*np.cos(theta)-(u-mx)*np.sin(theta))/(.32*width))
    lip=1-smooth((near-.82)/.34)
    coords=np.stack([a.reshape(x.shape),b.reshape(x.shape),mask],-1)
    grain,red,blue=sample(nex,root,np.zeros_like(data),coords).transpose(2,0,1)
    # Transfer middle frequencies in log space, retaining expression and
    # shading in the broad band. Reduce pigment outliers around the mouth.
    old=gray(data)
    exposure=np.log(24+old)
    eta=mask*(.84-.1*dark-.29*lip)
    target=np.exp(exposure-eta*(exposure-blur(exposure,8))+(.64-.29*lip)*np.clip(grain,-.4,.4))-24
    green=-(Y[0]*red+Y[2]*blue)/Y[1]
    weight=.58+.34*smooth((t-.58)/.55)
    chroma=data-old[...,None]
    dst=target[...,None]+(1-(weight*mask)[...,None])*chroma+weight[...,None]*np.stack([red,green,blue],-1)
    excess=smooth((np.linalg.norm(chroma,axis=-1)-17)/66)*stop
    dst-=(excess*.70)[...,None]*chroma
    return dst,(mask>0)|(excess>0)


def crease(material,eye):
    # Estimate contrast along the learned lid instead of drawing a second
    # eyelash across an existing one. Use the central 76% of the aperture.
    cx,cy,rx,ry,angle=eye
    x,y=np.meshgrid(np.linspace(-.76,.76,23),np.linspace(-1.2,1.45,34))
    u=cx+rx*x*np.cos(angle)-ry*y*np.sin(angle)
    v=cy+rx*x*np.sin(angle)+ry*y*np.cos(angle)
    strip=cv2.remap(gray(material),(u-.5).astype('f'),(v-.5).astype('f'),cv2.INTER_LINEAR)
    contrast=float(np.median(np.median(strip,axis=0)-strip.min(axis=0)))
    return float(.36*(1-smooth((contrast-.065)/.15)))


def blink(dst,field,rig,material,row):
    # A curved upper margin occludes the cornea as the lid moves down.
    # The registered closed key contributes only inside the two sockets.
    u,v=field[...,0],field[...,1]
    amount=float(row[11])
    active=np.zeros(u.shape,bool)
    if amount<=.01:
        return active
    projected=cv2.remap(material,u-.5,v-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    energy=blur(gray(dst),10)
    for cx,cy,rx,ry,angle in rig['eyes']:
        x=((u-cx)*np.cos(angle)+(v-cy)*np.sin(angle))/rx
        y=((v-cy)*np.cos(angle)-(u-cx)*np.sin(angle))/ry
        edge=np.maximum(.0,1-x*x)
        upper=edge*(-1+1.82*amount-.20*row[14])
        shape=smooth((1.55-np.hypot(x,y*.63))/.47)
        radial=np.sqrt(edge)
        lid=shape*smooth(amount/.64)*smooth((upper-y+.97)/.83)
        lid=np.maximum(lid,shape*smooth((amount-.54)/.4))
        corrected=projected*energy[...,None]*(1.02-.04*radial[...,None])
        dst+=lid[...,None]*(corrected-dst)
        depth=crease(material,(cx,cy,rx,ry,angle))
        contact=np.exp(-.5*np.square((y-upper)/.17))*radial*lid*amount
        dst*=1-depth*contact[...,None]
        active|=lid>0
    return active


def open_scene(a):
    src=a.source
    receipt=src/'result.json'
    require(not receipt.is_symlink(),'linked receipt')
    record=m.manifest(receipt)
    ident=record['identity']
    older,specs,rows,_=control(a.nex,a.control)
    proof=ident['lumen']
    require(proof['version']=='nex-lumen/1' and proof['programs']==sources()
            and proof['source']==digest(a.control/'result.json')
            and older['identity']==dict({k:v for k,v in ident.items() if k!='lumen'},nex=proof['base']),
            'different source film')
    index=ident['take']['job']['pair'].index(proof['actor'])
    require(len(record['frames'])==len(older['frames'])==280 and
            record['audio']['stems']==older['audio']['stems'],'incomplete film')
    for k,(f,h) in enumerate(zip(record['frames'],older['frames'])):
        require(f['tick']==k and f['role']==h['role'] and (f['role']==index or f==h),'changed role')
        validate(src/f'frame_{k:03d}.png',f['sha256'])
    for stem,sha in record['audio']['stems'].items():
        validate(src/(stem+'.wav'),sha)
    require(0<=proof['noise']<=1,'invalid noise estimate')
    return record,older,specs,rows,index


def grade(a):
    start=time.monotonic()
    record,older,specs,rows,index=open_scene(a)
    chart=Chart(a.nex,a.cache,older['identity'],specs,index)
    proof=record['identity']['lumen']
    try:
        require(proof['subject']==digest(chart.path),'changed subject')
        affine,surface,lid,assets=materials(a.nex,chart)
        require(proof['tint'] in (None,assets['material']),'changed tint')
        strength=float(smooth((proof['noise']-.35)/.45))
        version=dict(version='nex-softlight/1',assets=assets,programs=programs(),nex=digest(a.nex),
                     parent=digest(a.source/'result.json'),strength=strength)
        identity=dict(record['identity'],softlight=version)
        ticks=identity['ticks']
        work=m.checkpoint(a,identity,ticks)
        items=work['frames']
        first=len(items)
        if a.pause:
            require(0<a.pause<len(ticks)-first,'pause beyond end')
        run=dict(first=first,count=0,unet=0)
        work['runs'].append(run)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            surface.astype('<f4').tofile(root/'surface.f32')
            for k in ticks[first:]:
                name=f'frame_{k:03d}.png'
                item=record['frames'][k].copy()
                src=validate(a.source/name,item['sha256'])
                if item['role']!=index or (strength==0 and rows[k,11]<=.01):
                    m.seal(a.out/name,src.read_bytes())
                    validate(a.out/name,item['sha256'])
                else:
                    with Image.open(src) as im:
                        require(im.size==(704,396) and im.mode=='RGB','expected RGB')
                        data=np.asarray(im,dtype='f')
                    field=full(chart.sample(rows[k]))
                    if strength:
                        fresh,active=restore(a.nex,root,data,field,chart.rig,affine)
                        dst=data+strength*(fresh-data)
                    else:
                        dst,active=data.copy(),np.zeros(data.shape[:2],bool)
                    cover=blink(dst,field,chart.rig,lid,rows[k])
                    require(np.isfinite(dst).all(),'invalid colour')
                    pixels=np.clip(np.rint(dst),0,255).astype('uint8')
                    diff=(pixels!=data).any(axis=-1)
                    require(not (diff&~(cover|active)).any() and diff.sum()<diff.size,'background changed')
                    if diff.any():
                        buf=io.BytesIO()
                        Image.fromarray(pixels).save(buf,format='PNG',compress_level=2)
                        m.seal(a.out/name,buf.getvalue())
                        item.update(sha256=digest(a.out/name),soft_px=int(diff.sum()),lid_support=int(cover.sum()))
                    else:
                        m.seal(a.out/name,src.read_bytes())
                items.append(item)
                run.update(count=len(items)-first,seconds=time.monotonic()-start,rss_bytes=m.rss())
                m.publish(a.out/'progress.json',work)
                if run['count']==a.pause:
                    return dict(paused=len(items),unet=0)
        media=export(a,a.source,record['audio'])
        require(version['programs']==programs() and digest(a.nex)==version['nex'] and
                digest(a.source/'result.json')==version['parent'],'changed input')
        run.update(seconds=time.monotonic()-start,rss_bytes=m.rss())
        m.publish(a.out/'result.json',dict(work,**media))
        return dict(frames=len(items),modified=sum('soft_px' in f for f in items),resumed=first,unet=0)
    finally:
        chart.close()


if __name__=='__main__':
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('control',type=Path,help='original Faro take')
    p.add_argument('source',type=Path,help='completed Lumen film')
    p.add_argument('-o','--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('reparto'))
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--pause',type=int)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not __debug__ or a.out.exists()!=a.resume or a.pause is not None and not 0<a.pause<280:
        p.error('enable assertions, use a fresh folder or resume and valid pause')
    a.nex=a.nex.resolve()
    for path in (a.source,a.control,a.cache):
        if a.out.is_symlink() or path.is_symlink() or not path.is_dir() or path.resolve()==a.out.resolve() or (
            path.resolve() in a.out.resolve().parents or a.out.resolve() in path.resolve().parents):
            p.error('separate real directories required')
    try:
        print(json.dumps(grade(a),separators=(',',':')))
    except (ValueError,OSError,TypeError,KeyError) as error:
        raise SystemExit(str(error))
