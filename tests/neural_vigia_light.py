"""Analytical checks for the NEX night key and encoded Vigía remasters."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

import neural_vigia_delivery as delivery
from neural_vigia_delivery import sha, read

ROOT = Path(__file__).resolve().parents[1]
LIGHT = ROOT/'tools/neural/vigia_light.nex'


def planes(exe):
    with tempfile.TemporaryDirectory(prefix='faro-test-') as tmp:
        data = Path(tmp)/'depth.u16'
        def run(d,side,bad=False):
            proc = subprocess.run([exe,'run',LIGHT,str(d),str(side)],cwd=tmp,capture_output=True,timeout=45)
            if bad:
                assert proc.returncode!=0
                return
            proc.check_returncode()
            return np.asarray(proc.stdout.translate(None,b'[]').split(),dtype=float).reshape(128,128,2)
        y,x = np.indices((128,128))
        # Tilt a plane with exactly representable z samples. Verify the signed
        # normal, distance scaling, side and the depth discontinuity gate.
        count = 0
        for dx,dy in ((0,0),(1,0),(-1,0),(0,1),(1,-1)):
            raw = (32768+256*(x-64)*dx+256*(y-64)*dy).astype('<u2')
            raw[63,63] = 0
            data.write_bytes(raw.tobytes())
            for d in (32,128):
                for s in (-1,1):
                    grid = run(d,s)
                    assert not grid[0].any() and not grid[:,0].any()
                    assert not grid[62:65,63].any() and not grid[63,62:65].any()
                    u,v = -dx*d/128,-dy*d/128
                    dot = (.45+.81*s*u-.37*v)/np.sqrt(1+u*u+v*v)
                    edge=np.clip((1/np.sqrt(1+u*u+v*v)-.14)/.47,0,1)
                    weight=3*edge**2-2*edge**3
                    np.testing.assert_allclose(grid[4:30,4:30,0],weight,rtol=0,atol=1.e-12)
                    np.testing.assert_allclose(grid[4:30,4:30,1],weight*np.clip((dot+.22)/1.22,0,1),
                                               rtol=0,atol=1.e-12)
                    count+=1
        run(31,1,True)
        run(64,0,True)
        data.write_bytes(b'X')
        run(64,1,True)
    return dict(planes=count,rejected=3)


def audio_bytes(path):
    return subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',path,'-map','0:a:0',
                                    '-c:a','copy','-f','adts','-'],timeout=60)


def audit(exe,folder,out):
    take = json.loads(read(folder/'take.json'))
    doc = json.loads(read(out/'light.json'))
    delivery.header(take,exe)
    assert doc['take']==sha(read(folder/'take.json')) and doc['nex']==take['nex']
    assert doc['version']=='nex-faro/1' and doc['unet']==0 and not doc['preview']
    assert doc['light']==sha(read(LIGHT)) and doc['driver']==sha(read(ROOT/'faro'))
    if 'panel' in doc:
        assert doc['panel']==sha(read(LIGHT.with_name('penumbra_light.nex')))
    assert doc['side'] in (-1,1) and doc['wav']==take['wav']==sha(read(out/'mix.wav'))==sha(read(folder/'mix.wav'))
    assert sha(read(folder/'film.mp4'))==take['movie']
    assert sha(read(out/'film.mp4'))==doc['movie']!=take['movie']
    aac=audio_bytes(out/'film.mp4')
    assert aac and aac==audio_bytes(folder/'film.mp4')
    events,maps=delivery.replay(exe,take)
    delivery.timeline(take['records'],events,maps)
    assert doc['maps']==len(maps)
    for i,(item,src) in enumerate(zip(doc['records'],take['records'],strict=True)):
        assert item['tick']==i and item['angle']==src['projection']['yaw']
        assert item['png']!=src['png']==sha(read(folder/f'frame_{i:03}.png'))
    movie=out/'film.mp4'
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_packets',
                                             '-of','json',movie],timeout=60))
    delivery.clock(meta)
    def decode(*opts):
        return subprocess.check_output(['ffmpeg','-v','error','-nostdin','-xerror','-filter_threads','1',
                                        '-threads','1','-i',movie,*opts,'-threads','1','-'],timeout=90)
    frames=delivery.compare_frames(out,dict(doc,eye=take['eye']),events,
                                   decode('-map','0:v:0','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo'))
    sound=delivery.compare_audio(out/'mix.wav',decode('-map','0:a:0','-f','s16le'))
    cx,cy,d=take['eye']
    def patches(directory):
        with Image.open(directory/'frame_000.png') as photo:
            g=np.asarray(photo.convert('L'),dtype=float)
        values=[]
        for side in (-1,1):
            x,y=round(cx+side*.59*d),round(cy+.38*d)
            values.append(round(float(g[y-6:y+7,x-6:x+7].mean()),3))
        return dict(cheek=values,lower_left=round(float(g[267:298,58:89].mean()),3))
    before,after=map(patches,(folder,out))
    return dict(video=frames,audio=sound,aac_sha256=sha(aac),side=doc['side'],maps=len(maps),
                before=before,after=after,mp4=doc['movie'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--pair',type=Path,nargs=2)
    a=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    exe=a.nex.resolve()
    print(json.dumps(audit(exe,*a.pair) if a.pair else planes(exe)))
