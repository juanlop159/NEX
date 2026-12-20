"""Recheck two exported workers' replay folders on an independent host."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave

import numpy as np


def unpack(folder):
    d=json.loads((folder/'replay.json').read_text())
    assert d['version']=='nex-lumen-replay/1' and len(d['frames'])==280
    for name,h in d['files'].items():
        assert Path(name).name==name and hashlib.sha256((folder/name).read_bytes()).hexdigest()==h
    for name,h in d['stems'].items():
        assert name in ('accent','resonance','air','music') and d['files'][name+'.wav']==h
    assert len(d['stems'])==4
    cmd=['ffmpeg','-nostdin','-loglevel','error','-xerror','-threads','2','-i',folder/'master.mkv']
    sound=subprocess.check_output([*cmd,'-map','0:a','-c:a','copy','-f','s16le','pipe:1'],timeout=60)
    with wave.open(str(folder/'resonance.wav'),'rb') as w:
        assert len(sound)==2688000 and w.readframes(672000)==sound
    assert hashlib.sha256(sound).hexdigest()==d['master']['pcm_sha256']
    return d,cmd


def compare(left,right):
    a,one=unpack(left)
    b,two=unpack(right)
    for key in ('origin','subject','rows','stems','stills','steps'):
        assert a[key]==b[key],key
    assert all(x[0]==y[0] for x,y in zip(a['frames'],b['frames']))
    fmt=['-map','0:v','-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','pipe:1']
    n=704*396*3
    counts=[]
    peak=total=0
    hx,hy=hashlib.sha256(),hashlib.sha256()
    with subprocess.Popen(one+fmt,stdout=subprocess.PIPE) as x,subprocess.Popen(two+fmt,stdout=subprocess.PIPE) as y:
        try:
            for k in range(280):
                p,q=x.stdout.read(n),y.stdout.read(n)
                assert len(p)==len(q)==n and hashlib.sha256(p).hexdigest()==a['frames'][k][1]
                assert hashlib.sha256(q).hexdigest()==b['frames'][k][1]
                hx.update(p)
                hy.update(q)
                diff=np.abs(np.frombuffer(p,'u1').astype('i2')-np.frombuffer(q,'u1'))
                counts.append(int(np.count_nonzero(diff)))
                peak=max(peak,int(diff.max()))
                total+=int(diff.sum())
            assert not x.stdout.read(1) and not y.stdout.read(1)
            assert x.wait(timeout=30)==y.wait(timeout=30)==0
        except BaseException:
            x.kill()
            y.kill()
            raise
    assert hx.hexdigest()==a['master']['rgb24_sha256'] and hy.hexdigest()==b['master']['rgb24_sha256']
    changed=sum(x!=y for x,y in a['frames'])
    return dict(hosts=[a['machine'],b['machine']],matching_inputs=280,equal_stems=4,
                matching_outputs=counts.count(0),active_frames=changed,changed_channels=sum(counts),
                peak=peak,mae=total/(n*len(counts)),per_frame=counts)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('left',type=Path)
    p.add_argument('right',type=Path)
    args=p.parse_args()
    print(json.dumps(compare(args.left,args.right),indent=2))
