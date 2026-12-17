"""Isolated analytical surrogate: test production objective sharing, not model quality."""
import argparse
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/'tests/fixtures/identity_shared_surrogate'
PRODUCTION=('neural_identity_rollout.nex','neural_identity_correspondence.nex',
            'neural_motion_train.nex','neural_motion_rollout.nex','neural_motion_stencil.nex')

def check(exe,root,route):
    total=cases=before=after=0
    start=time.monotonic()
    for repeats,grad,(motion,identity),method in itertools.product((1,2),(0,1),((1,1),(0,1),(1,0),(0,0)),(0,1)):
        steps=1 if repeats==1 else 2
        p=subprocess.run([str(exe),route,str(root/'tools/check.nex'),*map(str,(repeats,grad,motion,identity,steps,method))],
                         cwd=root,capture_output=True,text=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
        assert p.returncode==0,(route,repeats,grad,motion,identity,method,p.stderr,p.stdout)
        lines=p.stdout.splitlines()
        assert lines[0]=='reference' and lines[-2]=='checked'
        ref=lines[1:lines.index('shared')]
        got=lines[lines.index('shared')+1:lines.index('checked')]
        assert ref.count('rollout')==ref.count('decode')==2*repeats*(1+identity)
        assert got.count('rollout')==got.count('decode')==2*repeats
        assert ref.count('reverse')==got.count('reverse')==2*repeats*grad*(1+identity)
        assert ref.count('decode_back')==got.count('decode_back')==ref.count('reverse')
        total+=int(lines[-1]);cases+=1;before+=ref.count('rollout');after+=got.count('rollout')
    assert (cases,total,before,after)==(32,2488,144,96)
    print(route,'PASS',cases,'cases',total,'exact scalar comparisons; forward',before,'->',after,'elapsed',time.monotonic()-start,flush=True)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='nex-video-sharing-') as tmp:
        root=Path(tmp);(root/'lib').mkdir();(root/'tools').mkdir()
        for name in PRODUCTION:shutil.copyfile(ROOT/'lib'/name,root/'lib'/name)
        shutil.copyfile(FIXTURE/'paired_train.nex',root/'lib/neural_paired_train.nex')
        shutil.copyfile(FIXTURE/'check.nex',root/'tools/check.nex')
        for route in ((a.route,) if a.route else ('run','interpret')):check(exe,root,route)
if __name__=='__main__':main()
