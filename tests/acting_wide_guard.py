"""A compromised cache, another take, or an edited PNG must not be published."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from acting_movie import ROOT,read


def check(exe,night,movie,photos,cache,temp):
    first=read(photos/'result.json')['frames'][0]['tick']
    part=f'{first:03d}'
    reasons=[]
    def refuse(expected,source=movie,rest=()):
        dest=temp/'out'
        proc=subprocess.run([ROOT/'plano',night,source,'--foto',str(first),'--nex',exe,'-o',dest,*rest],
                            text=True,capture_output=True,timeout=90)
        assert proc.returncode==2 and not proc.stdout and expected in proc.stderr and not dest.exists(),proc
        assert 'Traceback' not in proc.stderr
        reasons.append(expected)
    refuse('expected a matching --cine film',photos)
    refuse('different camera or source',rest=['--cache',cache,'--foco','37,90,27'])
    copy=temp/'modified'
    copy.mkdir()
    # All data mutations happen in separate files. No links to the originals.
    for name in ('cue.json','result.json','film.mp4','air.wav','music.wav','accent.wav','resonance.wav',
                 'frame_'+part+'.png'):
        shutil.copyfile(movie/name,copy/name)
    test=copy/'result.json'
    def rewrite(field,value):
        data=read(movie/'result.json')
        data['frames'][first][field]=value
        test.write_text(json.dumps(data))
    rewrite('signal',[0]*5)
    refuse('different frame controls',copy)
    doc=read(movie/'result.json')
    doc['volume']['maps'][str(first)]='0'*64
    test.write_text(json.dumps(doc))
    refuse('different head projection',copy)
    shutil.copyfile(movie/'result.json',test)
    (copy/('frame_'+part+'.png')).write_bytes(b'invalid')
    refuse('different frame_',copy,['--cache',cache])
    replica=temp/'cache'
    replica.mkdir()
    shutil.copyfile(cache/'identity.json',replica/'identity.json')
    shutil.copytree(cache/part,replica/part)
    (replica/part/'frame.png').write_bytes(b'invalid')
    refuse('different frame.png',rest=['--cache',replica])
    return dict(refusals=len(reasons),checks=reasons)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('nex','night','movie','photos','cache'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(check(a.nex.resolve(),a.night,a.movie,a.photos,a.cache,Path(folder).resolve())))
