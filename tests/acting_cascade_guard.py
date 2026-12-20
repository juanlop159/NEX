"""Reject altered hair fields, maps and shoot shortcuts before publishing a frame."""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from acting_movie import ROOT,read


def exercise(exe,shoot,night,take,box):
    reasons=[]
    out=box/'out'

    def reject(reason,command,*args):
        result=subprocess.run([ROOT/command,*args,'--nex',exe,'-o',out],text=True,
                              capture_output=True,timeout=120)
        assert result.returncode==2 and reason in result.stderr and not result.stdout,result
        assert 'Traceback' not in result.stderr and not out.exists()
        reasons.append(reason)

    reject('only a completed shoot folder','dirige','-r',shoot,'original')
    reject('need a visual output','dirige','-gr',shoot,'--audio')
    reject('missing','dirige','-r',box/'absent')
    changed=box/'shoot'
    changed.mkdir()
    for sub in ('foto','noche','toma'):
        (changed/sub).mkdir()
        shutil.copyfile(shoot/sub/'result.json',changed/sub/'result.json')
    for filename in ('request.json','result.json'):
        shutil.copyfile(shoot/filename,changed/filename)
    (changed/'request.json').write_bytes(b'{}')
    reject('changed or incomplete shoot','dirige','-r',changed)
    replica=box/'copy'
    replica.mkdir()
    for name in ('cue.json','film.mp4','air.wav','music.wav','accent.wav','resonance.wav','frame_028.png'):
        shutil.copyfile(take/name,replica/name)
    # A Matiz take needs its own neutral-mouth assets. Prove the intact
    # replica reaches the camera before changing exactly one hair field.
    original=read(take/'result.json')
    if 'matiz' in original:
        shutil.copytree(take/'matiz',replica/'matiz',symlinks=True)
    shutil.copyfile(take/'result.json',replica/'result.json')
    control=box/'control'
    clean=subprocess.run([ROOT/'plano',night,replica,'--foto','28','--nex',exe,'-o',control],
                         text=True,capture_output=True,timeout=120)
    assert clean.returncode==0 and json.loads(clean.stdout)['frames']==1,clean
    row=read(control/'result.json')['frames'][0]
    assert row['tick']==28 and row['input']==original['frames'][28]['sha256']
    assert (control/'frame_028.png').is_file()
    for part in ('version','cells','motion','field','missing','map','step'):
        doc=read(take/'result.json')
        v=doc['volume']
        if part=='version':
            v['cascade']['version']='invalid'
        elif part=='cells':
            v['cascade']['cells'][0]+=1
        elif part=='motion':
            v['motion'][28][-1]+=.0001
        elif part=='field':
            v['field']='0'*64
        elif part=='missing':
            assert sum(v['cascade']['cells'])>0
            del v['cascade']
        elif part=='map':
            v['maps']['28']='0'*64
        else:
            doc['frames'][28]['step']+=.00001
        (replica/'result.json').write_text(json.dumps(doc))
        reject('different head projection' if part in ('map','step') else 'different trajectories',
               'plano',night,replica,'--foto','28')
    return dict(refusals=len(reasons),reasons=reasons,control=row['sha256'],matiz='matiz' in original)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('nex','shoot','night','take'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(exercise(args.nex.resolve(),args.shoot,args.night,args.take,Path(folder))))
