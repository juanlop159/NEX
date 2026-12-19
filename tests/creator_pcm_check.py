"""Bit-exact supplemental PCM audit. The legacy native AAC check stays in axis_check."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def evidence(root):
    output={}
    for key in ('station','station-2','station-3'):
        movie=root/key/'film.mp4'
        pcm=subprocess.check_output(['ffmpeg','-nostdin','-loglevel','error','-xerror',
              '-cpuflags','0','-threads','1','-c:a','aac_fixed','-i',movie,
              '-map','0:a:0','-c:a','pcm_s16le','-f','s16le','-'])
        if len(pcm)!=672768*4:
            raise ValueError('wrong AAC frame count')
        output[key]=dict(source=hashlib.sha256(movie.read_bytes()).hexdigest(),
                         pcm=hashlib.sha256(pcm).hexdigest(),samples=len(pcm)//4)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('--verify',type=Path)
    a=p.parse_args()
    result=evidence(a.study)
    print(json.dumps(result,indent=2))
    if a.verify and result!=json.loads(a.verify.read_text()):
        raise SystemExit('PCM drift')
