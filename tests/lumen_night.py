"""Two-source matrix oracle, a material replay and NEX audio for the #198 kit."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from lumen_socket import Chart, HERE, control, digest, m, sources
from night import Night, lamps, limbus, weave


def rotation(x,y,z):
    a,b,c=np.deg2rad([x,y,z])
    yaw=[[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]
    pitch=[[1,0,0],[0,np.cos(b),np.sin(b)],[0,-np.sin(b),np.cos(b)]]
    roll=[[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]]
    return np.asarray(roll)@pitch@yaw


def oracle(nex,tmp,rows):
    challenge=rows.copy()
    rng=np.random.default_rng(843)
    for i,bound in ((16,1.6),(17,1.2),(1,39),(34,15),(35,15)):
        challenge[:,i]=rng.uniform(-bound,bound,len(rows))
    challenge[:,[18,52]]=rng.random((len(rows),2))
    peak=0
    for track in (rows,challenge):
        directions=lamps(nex,tmp,track)
        assert np.array_equal(directions,lamps(nex,tmp,track,'interpret'))
        for row,seen in zip(track,directions):
            k,v,p=row[16:19]
            fog=row[52]
            rot=rotation(*row[[1,34,35]])
            for i,light in enumerate(((k,v,.87),(1.63,-.66,.54))):
                n=np.linalg.norm(light)
                x,y,z=rot.T@(light/n)
                gain=(.18+.82*p)*np.exp(-.31*fog) if i==0 else .33+.22*fog
                expected=[x,y,z,gain*(.12+.88*max(z,0)),(.043+.026*fog+.033*i)/n]
                peak=max(peak,float(abs(seen[i]-expected).max()))
    assert peak<1e-10,peak
    bad=rows[:1].copy()
    bad[0,18]=1.01
    try:
        lamps(nex,tmp,bad)
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError('unphysical light power accepted')
    return peak


def bands():
    y,x=np.indices((128,128))
    def residual(phase):
        return np.abs(weave(np.float32(90+15*np.cos(2*np.pi*phase)))[12:-12,12:-12]).mean()
    assert residual(.42*x)>5 and residual(.42*y)<1e-4
    assert residual(.08*x)<1e-4 and residual(x*0)<1e-4
    y,x=np.indices((512,512))
    img=np.where(np.hypot(x+.5-268,y+.5-234)<11,24.,149.).astype('f')
    a,b,r,_=limbus(np.repeat(img[...,None],3,-1),(262,232,23,8,0),11)
    assert np.hypot(a-268,b-234)<1.5 and abs(r-11)<1


def check(nex,out):
    bands()
    source=HERE/'study/nai'
    archived=HERE/'turns/nai'
    receipt=m.manifest(source/'result.json')
    proof=receipt['identity']['lumen']
    assert proof['programs']==sources() and proof['actor']=='nai'
    out.mkdir()
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp=Path(folder)
        shutil.copyfile(source/'control.json',tmp/'result.json')
        assert digest(tmp/'result.json')==proof['source']
        base,specs,rows,cue=control(nex,tmp)
        result=dict(nex=digest(nex),peak=oracle(nex,tmp,rows),lights=4*len(rows),
                    optics={f:digest(HERE/f) for f in ('night.py','scatter.nex','socket.nex','continuity.py')},
                    frames={})
        fixture=HERE/'fixture'
        chart=Chart(nex,fixture,base['identity'],specs,0)
        try:
            assert digest(chart.path)==proof['subject']
            view=Night(nex,tmp,chart,rows,proof['noise'])
            for k in (0,61,158,170,194):
                file=fixture/f'{k:03d}.png'
                assert digest(file)==receipt['frames'][k]['sha256']
                with Image.open(file) as im:
                    original=np.asarray(im)
                rgb,stats=view.frame(original,rows[k],k)
                assert stats['changed']==(rgb!=original).any(-1).sum()>0
                assert stats['protected']>0 and (stats['aperture']==0)==(rows[k,11]>=.86)
                if k==158:
                    assert stats['rim']>0 and stats['weave']>0
                    assert np.array_equal(original[:,-96:],rgb[:,-96:])
                    assert not np.array_equal(np.asarray(Image.open(archived/'frame_158.png')),rgb)
                Image.fromarray(rgb).save(out/file.name)
                result['frames'][k]=dict(raw=hashlib.sha256(rgb.tobytes()).hexdigest(),**stats)
        finally:
            chart.close()
        # Synthesize from the cue, then check the WAV against the actual
        # previous delivery receipt. No rewritten movie or invented manifest.
        kit=out/'kit'
        kit.mkdir()
        audio=m.sound(SimpleNamespace(out=kit,nex=nex),cue)
        assert audio['stems']==receipt['audio']['stems']
        data=m.manifest(archived/'delivery.json')['sha256']
        for file in ('film.mp4','delivery.json'):
            shutil.copyfile(archived/file,kit/file)
        for name in ('film.mp4','music.wav','air.wav','resonance.wav','accent.wav'):
            assert digest(kit/name)==data[name]
        result['stems']=audio['stems']
    return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.nex.resolve(),a.out.resolve()),indent=2,allow_nan=False))
