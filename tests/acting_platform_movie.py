"""Compare two finished panoramas in lossless RGB and after H.264 decoding.

The reference must match the same take, projection and actor treatments.
Localize a red emitter, its floor return and the independent passing light
from pixel differences. This tests visible cues, not semantic recognition.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/acting'))
from wide_export import FFMPEG,SIZE,audio_hash,frames,movie,packets

W,H=SIZE
BYTES=3*W*H


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plans(old,new):
    recipe=old['request']
    update=new['request']
    tag=update.get('platform')
    assert isinstance(tag,dict) and recipe.get('platform') is None,'expected control then platform'
    assert old['camera']==new['camera']==recipe['camera']==update['camera'],'different camera'
    assert recipe['version']=='nex-wide-plan/1' and recipe['unet']==0
    assert recipe['fps']==20 and tuple(recipe['size'])==SIZE and recipe['frames'] in (160,280)
    # The control can predate the new plano option. Still bind the entire
    # original actor pipeline and all unrelated camera tools to the pair.
    before,after=recipe['programs'],update['programs']
    assert update==dict(recipe,platform=tag,programs=after),'different take or treatments'
    assert after==dict(before,tools=after['tools']),'different renderer or host'
    for name,stamp in before['tools'].items():
        if name not in ('plano','panorama.py'):
            assert after['tools'][name]==stamp,('different tool',name)
    for doc in (old,new):
        assert doc['version']=='nex-panorama/1' and doc['preview'] is False and doc['unet']==0
        assert len(doc['frames'])==recipe['frames']
        stamp=sha(json.dumps(doc['request'],sort_keys=True,separators=(',',':'),
                             allow_nan=False).encode('ascii'))
        for k,row in enumerate(doc['frames']):
            assert row['tick']==k and row['camera']==stamp,('changed timeline or plan',k)
            assert row['input']==old['frames'][k]['input'],('different input',k)
    return tag


def metadata(folder):
    path=folder/'result.json'
    assert path.is_file() and not path.is_symlink()
    data=path.read_bytes()
    return json.loads(data),sha(data)


def verify(folder,doc,n):
    video=folder/'film.mp4'
    paths=frames(folder,n)
    source=packets(video,n,SIZE)
    receipt=doc['export']
    assert receipt['mp4']==sha(video.read_bytes()),'changed MP4'
    assert receipt['frames']==n and receipt['samples']==n*2400
    assert receipt['packets']==len(source[1]) and receipt['aac_packets_sha256']==audio_hash(source)
    assert 0<=receipt['last_frame_mae']<=receipt['max_frame_mae']<5
    return paths,source


@contextmanager
def decode(folder):
    cmd=[*FFMPEG,*movie(folder/'film.mp4'),'-map','0:v:0','-fps_mode','passthrough',
         '-pix_fmt','rgb24','-threads','1','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        try:
            yield proc.stdout
            assert not proc.stdout.read(1) and proc.wait(timeout=30)==0,'incomplete video'
        finally:
            if proc.poll() is None:
                proc.kill()


def frame(path,row,rgb,pipe):
    assert sha(path.read_bytes())==row['sha256'],('changed PNG',path.name)
    with Image.open(path,formats=['PNG']) as im:
        assert im.mode=='RGB' and im.size==SIZE
        image=np.asarray(im)
    rgb.update(image.tobytes())
    raw=pipe.read(BYTES)
    assert len(raw)==BYTES,('short decode',path.name)
    decoded=np.frombuffer(raw,np.uint8).reshape(H,W,3)
    error=float(np.abs(np.subtract(image,decoded,dtype=np.int16)).mean())
    assert error<5,('decoded frame MAE',path.name,error)
    return image,decoded,error


def portrait(old,new,shift,k):
    assert shift in (-64,-32,0,384,416,448)
    side=slice(384,None) if shift>=384 else slice(0,512)
    assert np.array_equal(old[:,side],new[:,side]),('changed portrait',k)


class Cues:
    """Use declared locations as search windows, never sample the renderer."""
    def __init__(self,tag,shift,n):
        cx,cy=tag['red']
        bx,by=tag['base']
        hx,hy=tag['horizon']
        r=tag['radius']
        assert all(type(t) in (int,float) and np.isfinite(t) for t in (cx,cy,bx,by,hx,hy,r))
        left=0 if shift>=384 else 512
        side=1 if shift>=384 else -1
        assert tag['version']=='nex-platform/1' and tag['side']==side
        assert 7<=r<=14 and 155<=hy<=294 and 5*r<=by-hy<=10*r and by<=365
        assert left+6*r<=bx<=left+384-6*r and 8*r<=side*(hx-bx)<=24*r
        assert left+96<=hx<=left+288 and by-17*r>=5
        # At 10 radii above the foot, the horizon can cross the lens.
        # Its optical centre still has to project onto the lower lamp.
        assert abs(cx-bx-.1*side*r)<.001 and abs(cy-by+10.15*r)<.001,'misplaced lens'
        key=np.asarray(tag['key'],float)
        assert key.shape==(n,2) and np.isfinite(key).all()
        x,energy=key.T
        assert (energy>=0).all() and (energy<=1).all() and np.ptp(energy)>.5
        self.low=int(energy.argmin())
        self.high=int(energy.argmax())
        y,u=np.ogrid[:H,:W]
        y=y+.5
        u=u+.5
        distance=np.hypot(u-cx,y-cy)/r
        self.core=np.nonzero(distance<1.15)
        self.surround=np.nonzero((distance>=1.7)&(distance<2))
        # A reflection occupies multiple rows, separate from the post.
        floor=(y>by+3)&(u>=left)&(u<left+384)
        self.reflection=np.nonzero(floor&(abs(u-cx)<2.5*r))
        # Compare identical floor coordinates in the brightest and dimmest
        # exposure. Do not count the fixed lamp as part of the passing light.
        self.key=np.nonzero(floor&(abs(u-x[self.high])<max(40,4*r))&(abs(u-cx)>2.5*r))
        assert len(self.key[0])>256,'key outside visible floor'
        self.red=[]
        self.rows=[]
        self.return_pixels=[]
        self.exposures={}

    def sample(self,old,new,k):
        r,g,b=new[self.core].astype(np.int16).T
        gain=r-old[self.core][:,0]
        lit=(r>=110)&(r-np.maximum(g,b)>=45)&(gain>=45)
        assert lit.mean()>.25 and r.mean()>new[self.surround][:,0].mean()+40,('missing red core',k)
        self.red.append(float(lit.mean()))

        r,g,b=new[self.reflection].astype(np.int16).T
        dr,dg,db=(new[self.reflection].astype(np.int16)-old[self.reflection]).T
        reflected=(dr>=16)&(dr-np.maximum(dg,db)>=10)&(r-np.maximum(g,b)>=15)
        rows=self.reflection[0]
        active=int((np.bincount(rows[reflected])>=3).sum())
        assert active>=max(5,np.ptp(rows)*.08),('missing red return',k,active)
        self.rows.append(active)
        self.return_pixels.append(int(reflected.sum()))
        if k in (self.low,self.high):
            self.exposures[k]=new[self.key].astype(np.int16)-old[self.key]

    def summary(self):
        dr,dg,db=(self.exposures[self.high]-self.exposures[self.low]).T
        warm=(dr>=16)&(dg>=8)&(dr-db>=6)
        assert warm.mean()>=.01,('missing passing light',self.low,self.high,int(warm.sum()))
        return dict(min_lit_fraction=min(self.red),min_reflection_rows=min(self.rows),
                    min_reflection_pixels=min(self.return_pixels),low=self.low,high=self.high,
                    warm_pixels=int(warm.sum()),warm_fraction=float(warm.mean()),
                    warm_gain_rgb=[float(c[warm].mean()) for c in (dr,dg,db)])


def audit(base,variant):
    (a,ah),(b,bh)=metadata(base),metadata(variant)
    tag=plans(a,b)
    n=len(a['frames'])
    shift=a['camera']['x']
    png,video=(Cues(tag,shift,n) for _ in range(2))
    paths,sound=verify(base,a,n)
    updated,track=verify(variant,b,n)
    assert sound==track,'different timed AAC'
    rgb1,rgb2=hashlib.sha256(),hashlib.sha256()
    changes=0
    peak=0.
    with decode(base) as p,decode(variant) as q:
        for k,(path,newpath) in enumerate(zip(paths,updated,strict=True)):
            old,original,e1=frame(path,a['frames'][k],rgb1,p)
            new,encoded,e2=frame(newpath,b['frames'][k],rgb2,q)
            peak=max(peak,e1,e2)
            portrait(old,new,shift,k)
            changes+=int(np.any(old!=new,axis=2).sum())
            png.sample(old,new,k)
            video.sample(original,encoded,k)
    assert rgb1.hexdigest()==a['export']['rgb'] and rgb2.hexdigest()==b['export']['rgb']
    assert metadata(base)[1]==ah and metadata(variant)[1]==bh,'changed manifest'
    return dict(frames=n,changed_pixels=changes,portrait_pixels=n*H*512,portrait_changes=0,
                aac_packets=len(sound[1]),samples=n*2400,original_result=ah,variant_result=bh,
                aac_packets_sha256=audio_hash(sound),max_frame_mae=peak,
                png=png.summary(),h264=video.summary())


def self_test():
    rejected=[]
    def refuse(reason,fn,*args):
        try:
            fn(*args)
        except AssertionError as exc:
            assert exc.args[0][0]==reason,exc
            rejected.append(reason)
        else:
            raise AssertionError('accepted '+reason)

    # In-memory colour swatches only. Exercise both camera sides, weak
    # support, no emitter, no specular return and a static or cool key.
    old=np.zeros((H,W,3),np.uint8)
    for shift,x,side in ((384,120,1),(-64,776,-1)):
        key=x+130*side
        # Exercise both a normal placement and the far edge of the horizon range.
        tag=dict(version='nex-platform/1',side=side,red=[x+side,208.5],radius=10,
                 horizon=[x+140*side,240 if side==1 else 210],base=[x,310],key=[[key,0],[key,1]])
        patch=old.copy()
        patch[200:216,x-8:x+8]=[220,60,25]
        field=Cues(tag,shift,2)
        refuse('missing red core',field.sample,old,old,0)
        refuse('missing red return',field.sample,old,patch,0)
        patch[350:400,x-3:x+3]=[70,22,20]
        for hue in ([0,0,0],[50,60,90],[90,56,28]):
            field=Cues(tag,shift,2)
            field.sample(old,patch,0)
            on=patch.copy()
            on[350:400,key-10:key+10]=hue
            field.sample(old,on,1)
            if hue[0]==90:
                assert field.summary()['warm_pixels']==1000
            else:
                refuse('missing passing light',field.summary)
        portrait(old,patch,shift,0)
        patch[250,384 if shift>0 else 511,0]=1
        refuse('changed portrait',portrait,old,patch,shift,0)
    return dict(refusals=rejected)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    if sys.argv[1:]==['--self-test']:
        result=self_test()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('original',type=Path)
        parser.add_argument('variant',type=Path)
        args=parser.parse_args()
        result=audit(args.original,args.variant)
    print(json.dumps(result,separators=(',',':'),allow_nan=False))
