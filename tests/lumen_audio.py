"""Diagnose the original Axis AAC check. Never substitute another decoder in that check."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np


def audit(root):
    baseline=json.loads((root/'measure.json').read_text())['audio']
    report={'machine':platform.machine(),'ffmpeg':subprocess.check_output(
        ['ffmpeg','-version'],text=True).splitlines()[0],'expected':baseline,'decoders':{}}
    for name,flags in [('native',[]),('scalar',['-cpuflags','0']),('fixed',['-cpuflags','0','-threads','1','-c:a','aac_fixed'])]:
        hashes={}
        counts={}
        for suffix in ('','-2','-3'):
            movie=root/('station'+suffix)/'film.mp4'
            data=subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error',*flags,
                '-i',movie,'-vn','-c:a','pcm_s16le','-f','s16le','-'])
            samples=np.frombuffer(data,dtype='<i2').reshape(-1,2)
            if len(samples)!=672768:
                raise ValueError('unexpected length')
            hashes[movie.parent.name]=hashlib.sha256(data).hexdigest()
            if suffix:
                counts[suffix]=int(np.count_nonzero((previous!=samples).any(axis=1)))
            previous=samples
        report['decoders'][name]=dict(pcm=hashes,counts=counts,delta={
            key:count-baseline[key]['decoded_samples_changed'] for key,count in counts.items()})
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
