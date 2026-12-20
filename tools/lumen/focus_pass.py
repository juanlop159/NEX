"""Replay a verified reverse in a private renderer with depth-aware cheek focus."""
import argparse
import io
import json
from pathlib import Path
import subprocess
import tempfile

from chart import HERE,WEIGHTS,Image,beacon,cv2,digest,full,m,np,require,smooth
from continuity import ENV
from finish import validate
from jaw import inputs
from relief import sample
import projector


def cap(nex,tmp,alpha,mask,zone):
    # Outside the transition the analytic cap is one or the weight
    # vanishes. Keep those samples bit-identical and out of the kernel.
    take=(zone>0)&(mask<.60)&(alpha>0)
    if not take.any():
        return alpha
    data=np.stack([v[take] for v in (alpha,mask,zone)],axis=1).astype('<f4')
    require(np.isfinite(data).all(),'invalid focus samples')
    (tmp/'focus.f32').write_bytes(data.tobytes())
    subprocess.run([nex,'run',HERE/'focus_cap.nex',str(len(data))],cwd=tmp,env=ENV,
                   check=True,timeout=30)
    raw=(tmp/'focus-out.f32').read_bytes()
    require(len(raw)==4*len(data),'truncated focus result')
    values=np.frombuffer(raw,dtype='<f4')
    require(np.all((values>=0)&(values<=data[:,0])),'increased focus coverage')
    corrected=alpha.copy()
    corrected[take]=values
    return corrected


class Optics:
    def __init__(self,nex,tmp,player):
        self.nex,self.tmp,self.player=nex,tmp,player
        self.original=projector.focus
        self.calls=[]

    def __call__(self,rgb,alpha,amount):
        body=self.player.mesh
        row=body.row
        x,y=projector.camera(row)
        u,v=body.local(x,y)
        moving=sample(self.player.matte,body.uv[...,0]+body.offset,body.uv[...,1])[...,0]
        # Work in interocular units and follow the actor's side. Fade
        # before the exposed ear displaces the front plate in a turn.
        region=(smooth((row[27]*u-.70)/.24)*smooth((v+.09)/.24)*
                smooth((body.lip*.84-v)/.32)*smooth((20-abs(row[1]))/15))
        # Keep loose hair sharp where the moving plate actually covers
        # the temple. Shrink the extension in the 0.25..0.57 transition.
        temple=(smooth((row[27]*u-.79)/.22)*smooth((v+1.15)/.44)*
                smooth((.30-v)/.32)*smooth((20-abs(row[1]))/15))
        mask,zone,upper=full(np.stack([moving,region,temple],axis=2)).transpose(2,0,1)
        zone=np.maximum(zone,upper*smooth((.57-mask)/.32))
        trial=cap(self.nex,self.tmp,alpha,mask,zone)
        self.calls.append(int((trial!=alpha).sum()))
        return self.original(rgb,trial,amount)


def run(a):
    # This executable runs in its own process. Only the second rendering
    # uses this optical operator. Nothing in the archived engine changes.
    decoder=a.weights/'taesd_decoder.safetensors'
    validate(decoder,WEIGHTS['taesd_decoder'])
    a.actor=m.manifest(a.scene/'scene/control/result.json')['identity']['take']['job']['pair'][1]
    root,doc,rows,role,actor=inputs(a)
    require(role==1,'expected reverse shot')
    cv2.setNumThreads(1)
    prepare,tail=m.decoder(decoder,a.backend)
    validate(decoder,WEIGHTS['taesd_decoder'])
    a.out.mkdir()
    records=[]
    player=beacon.Player(a.nex,*actor,prepare)
    try:
        with tempfile.TemporaryDirectory(dir=a.out) as tmp:
            optics=Optics(a.nex,Path(tmp),player)
            for k,row in enumerate(rows):
                if row[0]!=role or abs(row[1])>=20:
                    continue
                name=f'frame_{k:03d}.png'
                original,_=player.draw(row,'live',tail)
                path=validate(root/name,doc['frames'][k]['sha256'])
                with Image.open(path,formats=['PNG']) as im:
                    require(im.mode=='RGB' and np.array_equal(original,np.asarray(im)),
                            'different focus replay at '+str(k))
                optics.calls.clear()
                projector.focus=optics
                try:
                    candidate,_=player.draw(row,'live',tail)
                finally:
                    projector.focus=optics.original
                require(len(optics.calls)==1,'unexpected optical pipeline')
                encoded=io.BytesIO()
                Image.fromarray(candidate).save(encoded,format='PNG',compress_level=2)
                m.seal(a.out/name,encoded.getvalue())
                records.append(dict(tick=k,alpha=optics.calls[0],sha256=digest(a.out/name)))
    finally:
        player.mesh.raster.close()
    print(json.dumps(dict(version='nex-focus/1',control=digest(root/'result.json'),
                          decoder=WEIGHTS['taesd_decoder'],frames=records,unet=0)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('nex','scene','cache','weights','out'):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    a.nex=a.nex.resolve()
    if not __debug__ or a.out.exists() or any(a.out.resolve().is_relative_to(x.resolve())
                                               for x in (a.scene,a.cache,a.weights)):
        p.error('enable assertions and use a separate new directory')
    run(a)
