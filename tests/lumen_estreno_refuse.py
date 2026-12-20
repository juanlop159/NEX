"""Fail closed on cross-scene swaps and replayed or changed receipts. Originals stay read-only."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def run(a,tmp):
    attempts=[]
    def reject(tool,reason,*args):
        dest=tmp/f'out{len(attempts)}'
        p=subprocess.run([sys.executable,ROOT/tool,*args,'--nex',a.nex,'-o',dest],
                         capture_output=True,text=True,timeout=60)
        assert p.returncode!=0 and not dest.exists() and reason in p.stderr and 'Traceback' not in p.stderr,p
        attempts.append(reason)
    scene,show,opening=a.scene,a.show,a.opening
    reject('iris','open-eye',scene,show,'-f','21','--cache',a.cache)
    reject('iris','not allowed',scene,show,'-f','57','--film','--cache',a.cache)
    reject('estreno','--arco requires',scene,show,'--arco')
    reject('estreno','--arco requires',scene,'--arco','--natural')
    reject('estreno','without render flags',scene,show,opening,'--pivote')
    reject('estreno','not allowed',scene,show,opening,'--arco','--iris',show)
    reject('estreno','--arco requires',scene,show,'--foco')
    reject('estreno','--arco requires',scene,'--natural','--foco')
    (tmp/'weights').mkdir()
    reject('estreno','expected verified decoder',scene,show,opening,'--foco','--weights',tmp/'weights')
    altered=tmp/'altered'
    altered.mkdir()
    doc=json.loads((opening/'result.json').read_bytes())
    def mismatch(msg):
        (altered/'result.json').write_text(json.dumps(doc))
        reject('estreno',msg,scene,show,altered)
    original=doc['identity'].copy()
    doc['identity']['night']='0'*64
    mismatch('different reopening')
    doc['identity']=original
    doc['frames'][44]['yaw']+=1
    mismatch('different pose')
    doc['frames'][44]['yaw']-=1
    doc['audio']['accent_sample']+=1
    mismatch('different audio')
    doc['audio']['accent_sample']-=1
    doc['changes'][0]['tick']+=1
    mismatch('inconsistent reopening')
    linked=tmp/'linked'
    linked.symlink_to(show,target_is_directory=True)
    reject('estreno','linked path',scene,linked)
    if a.other:
        reject('estreno','different performance',scene,a.other)
    return dict(rejected=len(attempts))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('scene',type=Path)
    p.add_argument('show',type=Path)
    p.add_argument('opening',type=Path)
    p.add_argument('--cache',type=Path,default=Path('reparto'))
    p.add_argument('--other',type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        print(json.dumps(run(a,Path(td))))
