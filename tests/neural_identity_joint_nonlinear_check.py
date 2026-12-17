"""Isolated nonlinear trajectory/decoder control, not the production transformer."""
import argparse
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from neural_identity_shared_surrogate_check import ROOT,FIXTURE,PRODUCTION

def check(exe,root,route,quick):
    total=cases=before=after=back0=back1=finite_count=0
    worst=fd=0.;start=time.monotonic()
    configs=itertools.product((1,2),((1,1),(0,1),(1,0),(0,0)),(0,1))
    if quick:configs=((1,(1,1),1),(2,(1,1),0))
    for repeats,(motion,identity),method in configs:
        steps=1 if repeats==1 else 2
        p=subprocess.run([str(exe),route,str(root/'tools/check.nex'),*map(str,(repeats,1,motion,identity,steps,method))],
                         cwd=root,capture_output=True,text=True,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=120)
        assert p.returncode==0,(route,repeats,motion,identity,method,p.stderr,p.stdout)
        lines=p.stdout.splitlines()
        assert lines[0]=='reference' and lines[-2]=='finite'
        ref=lines[1:lines.index('shared')]
        got=lines[lines.index('shared')+1:lines.index('checked')]
        at=lines.index('checked')
        assert ref.count('rollout')==ref.count('decode')==2*repeats*(1+identity)
        assert got.count('rollout')==got.count('decode')==2*repeats
        assert ref.count('reverse')==ref.count('decode_back')==ref.count('rollout')
        assert got.count('reverse')==got.count('decode_back')==got.count('rollout')
        back0+=ref.count('reverse');back1+=got.count('reverse')
        worst=max(worst,float(lines[at+1]));total+=int(lines[at+2])
        fd=max(fd,float(lines[-1]));finite_count+=3
        cases+=1;before+=ref.count('rollout');after+=got.count('rollout')
    if not quick:assert (cases,total,before,after,back0,back1,finite_count)==(16,1196,72,48,72,48,48)
    print(route,'PASS',cases,'nonlinear cases',total,'comparisons; forward',before,'->',after,
          'reverse',back0,'->',back1,'max joint delta',worst,'finite differences',finite_count,
          'max error',fd,'elapsed',time.monotonic()-start,flush=True)

def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--route',choices=('run','interpret'));p.add_argument('--quick',action='store_true');a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='nex-video-joint-nonlinear-') as tmp:
        root=Path(tmp);(root/'lib').mkdir();(root/'tools').mkdir()
        for name in PRODUCTION:shutil.copyfile(ROOT/'lib'/name,root/'lib'/name)
        shutil.copyfile(FIXTURE/'paired_train_nonlinear.nex',root/'lib/neural_paired_train.nex')
        shutil.copyfile(FIXTURE/'check_nonlinear.nex',root/'tools/check.nex')
        for route in ((a.route,) if a.route else ('run','interpret')):check(exe,root,route,a.quick)
if __name__=='__main__':main()
