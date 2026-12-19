"""Constrain a generated 2x mosaic to reproduce every original RGB block average."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, __version__ as pillow

from flow import box, luma
from render import HERE, WEIGHTS, digest
from worker import require


def blocks(x):
    h,w,c = x.shape
    return x.reshape(h//2,2,w//2,2,c).transpose(0,2,1,3,4).reshape(h//2,w//2,4,c)


def pixels(x):
    h,w,_,c = x.shape
    return x.reshape(h,w,2,2,c).transpose(0,2,1,3,4).reshape(2*h,2*w,c)


def consistent(base,raw):
    h,w,c = base.shape
    require(c==3 and raw.shape==(2*h,2*w,3) and base.dtype==raw.dtype==np.uint8,'RGB8 2x pair required')
    start = np.asarray(Image.fromarray(base).resize((2*w,2*h),Image.Resampling.LANCZOS))
    # Restore the exact original block sum. Give priority to the pixels
    # with the most headroom when highlights or shadows would clip.
    q = blocks(start.astype('i'))
    goal = 4*base.astype('i')
    for _ in range(4):
        diff = goal-q.sum(axis=2)
        sign = np.sign(diff)
        room = np.where(sign[:,:,None]>0,255-q,q)
        count = np.maximum(1,(room>0).sum(axis=2))
        step,remainder = np.divmod(abs(diff),count)
        extra = (room>0).cumsum(axis=2)<=remainder[:,:,None]
        q += (sign[:,:,None]*np.minimum(room,step[:,:,None]+extra)).astype('i')
    require(np.array_equal(q.sum(axis=2),goal),'failed to conserve area')
    # Raw diffusion may relight eyes or move contours. Transfer only a
    # small, locally gated high-frequency luminance residual.
    error = np.abs(blocks(raw.astype('f')).mean(axis=2)-base).mean(axis=-1)
    trust = 1/(1+(box(error,2)/16)**2)
    y = luma(raw.astype('f'))
    detail = blocks((y-box(y,1))[...,None])[...,0]
    residual = np.clip((detail-detail.mean(axis=2,keepdims=True))*trust[...,None],-10,10)
    residual = np.rint(residual).astype('i')
    # Move integer intensity between pixels in a pair. All three channels
    # get the same signed change, including in saturated regions.
    original = q.copy()
    for i,j in ((0,3),(1,2),(0,1),(2,3),(0,2),(1,3)):
        desired = np.rint((residual[:,:,i]-residual[:,:,j])*.5).astype('i')
        lo = -np.minimum(q[:,:,i].min(-1),255-q[:,:,j].max(-1))
        hi = np.minimum(q[:,:,j].min(-1),255-q[:,:,i].max(-1))
        a = q[:,:,i,0]-original[:,:,i,0]
        b = q[:,:,j,0]-original[:,:,j,0]
        lo = np.maximum(lo,np.maximum(-10-a,b-10))
        hi = np.minimum(hi,np.minimum(10-a,b+10))
        delta = np.clip(desired,lo,hi)
        q[:,:,i] += delta[...,None]
        q[:,:,j] -= delta[...,None]
        residual[:,:,i] -= delta
        residual[:,:,j] += delta
    diff = q-original
    require(np.array_equal(q.sum(axis=2),goal) and q.min()>=0 and q.max()<=255,
            'changed a source block')
    require(np.all(diff==diff[:,:,:,:1]) and abs(diff).max()<=10,'changed chroma or excess detail')
    return pixels(q).astype('uint8'),dict(raw_area_mae=float(error.mean()),raw_area_max=float(error.max()),
        area_mae=0,maximum_luma_transfer=int(abs(diff).max()),pixels_with_transfer=int(np.count_nonzero(diff[...,0])),
        mean_abs_transfer=float(np.abs(diff).mean()))


def finish(folder,out):
    begin = time.monotonic()
    receipt = folder/'receipt.json'
    require(receipt.stat().st_size<=262144,'oversized receipt')
    doc = json.loads(receipt.read_bytes())
    require(doc['version']=='nex-mosaic/1' and doc['weights']==WEIGHTS,'expected NEX mosaic')
    def load(name,factor):
        p = folder/name
        require(not p.is_symlink() and p.stat().st_size<=2**23 and digest(p)==doc['outputs'][name],
                'mosaic artifact mismatch')
        with Image.open(p) as image:
            require(image.format=='PNG' and image.mode=='RGB' and max(image.size)<=1280 and
                    image.size==(doc['job']['width']*factor,doc['job']['height']*factor),'invalid PNG')
            return np.asarray(image)
    result,metrics = consistent(load('base.png',1),load('image.png',2))
    out.mkdir(parents=True,exist_ok=False)
    Image.fromarray(result).save(out/'consistent.png')
    report = dict(version='nex-consistency/1',source_sha256={f:digest(HERE/f)
                  for f in ('consistency.py','flow.py')},receipt_sha256=digest(receipt),
                  png_sha256=digest(out/'consistent.png'),numpy=np.__version__,pillow=pillow,
                  elapsed_s=time.monotonic()-begin,**metrics)
    (out/'quality.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    opts = p.parse_args()
    print(json.dumps(finish(opts.folder,opts.out)))
