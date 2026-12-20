"""Ablate focus coverage at the far cheek. Run alone on a verified reverse shot."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from lumen_eyes import digest
from lumen_rgb import raw,receipt
from chart import Image,WEIGHTS,beacon,cv2,full,m,np,smooth
from jaw import inputs
from relief import sample
import projector


def limit(player,row,records,temple):
    focus=projector.focus
    body=player.mesh
    def render(rgb,alpha,amount):
        # The underlying plate already includes the background. Do not
        # promote a patch to full focus solely on the fitted skull shape.
        x,y=projector.camera(row)
        u,v=body.local(x,y)
        support=sample(player.matte,body.uv[...,0]+body.offset,body.uv[...,1])[...,0]
        cheek=(smooth((row[27]*u-.70)/.24)*smooth((v+.09)/.24)*
               smooth((body.lip*.84-v)/.32)*smooth((20-abs(row[1]))/15))
        mask,zone=full(np.stack([support,cheek],axis=2)).transpose(2,0,1)
        if temple:
            # Independent CPU reference. Only extend on the outer temple.
            outer=smooth((row[27]*u-.79)/.22)*smooth((v+1.15)/.44)
            outer*=smooth((.30-v)/.32)*smooth((20-abs(row[1]))/15)
            envelope=full(outer[...,None])[...,0]*(1-smooth((mask-.25)/.32))
            zone=np.maximum(zone,envelope)
        cap=smooth((mask-.25)/.35)
        trial=alpha-zone*np.maximum(0,alpha-cap)
        assert np.isfinite(trial).all() and np.all((trial>=0)&(trial<=alpha))
        records.append(int((trial!=alpha).sum()))
        return focus(rgb,trial,amount)
    return render


def probe(a):
    source=a.scene/'scene/control'
    decoder=a.weights/'taesd_decoder.safetensors'
    assert not decoder.is_symlink() and digest(decoder)==WEIGHTS['taesd_decoder']
    who=receipt(source)['identity']['take']['job']['pair'][1]
    request=SimpleNamespace(**vars(a),actor=who)
    root,doc,rows,role,actor=inputs(request)
    assert role==1 and root==source
    cv2.setNumThreads(1)
    prepare,tail=m.decoder(decoder,request.backend)
    player=beacon.Player(a.nex,*actor,prepare)
    try:
        a.out.mkdir()
        report=[]
        for k in a.frames:
            row=rows[k]
            assert row[0]==1
            original=raw(root,doc,k)
            control,_=player.draw(row,'live',tail)
            assert np.array_equal(control,original),k
            records=[]
            # Instrument this process only. Leave the hashed renderer, all
            # radiances, lens and final fog untouched in the cached take.
            with patch.object(projector,'focus',limit(player,row,records,a.sien)):
                image,_=player.draw(row,'live',tail)
            assert len(records)==1
            change=(image!=original).any(-1)
            if abs(row[1])>=20:
                assert not change.any() and records==[0]
            target=a.out/f'frame_{k:03d}.png'
            Image.fromarray(image).save(target,compress_level=2)
            report.append(dict(tick=k,alpha=records[0],pixels=int(change.sum()),
                               source=doc['frames'][k]['sha256'],trial=digest(target)))
        assert any(d['pixels'] for d in report)
        m.publish(a.out/'probe.json',dict(version='nex-focus-probe/1',temple=a.sien,source=digest(root/'result.json'),
            script=digest(Path(__file__)),decoder=digest(decoder),frames=report,unet=0))
        print(json.dumps({d['tick']:d['pixels'] for d in report}))
    finally:
        player.mesh.raster.close()


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','scene','cache','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--sien',action='store_true',help='also test the hair-protected temple extension')
    p.add_argument('--weights',type=Path,default=Path.home()/'nex-sd15-pesos')
    p.add_argument('--frames',type=int,nargs='+',default=[85,86,87,116,241])
    a=p.parse_args()
    a.nex=a.nex.resolve()
    if len(set(a.frames))!=len(a.frames) or not all(0<=k<280 for k in a.frames):
        p.error('distinct ticks in the take required')
    if a.out.exists() or any(a.out.resolve().is_relative_to(path.resolve()) for path in (a.scene,a.cache,a.weights)):
        p.error('choose a new output separate from inputs')
    probe(a)
