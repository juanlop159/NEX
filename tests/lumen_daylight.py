"""Test NEX plan parity, explicit inference cost and optional real daylight receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
PROGRAM=ROOT/'tools/lumen/portrait.nex'
CAST=ROOT/'tools/beacon/cast.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(nex,path,plan):
    sys.path.insert(0,str(ROOT/'tools/casting'))
    from fit import fit,Reject
    from render import WEIGHTS
    receipt=json.loads((path/'actor.json').read_bytes())
    report=json.loads((path/'result.json').read_bytes())
    assert report['version']=='nex-portrait/1' and report['unet']==receipt['unet']==20
    assert receipt['version']=='nex-actor/1' and receipt['job']==plan
    assert receipt['weights']==WEIGHTS and receipt['keys_sha256'] is None
    assert receipt['source_sha256']==sha(ROOT/'tools/neural/portrait_cast.py')
    assert report['program']==sha(PROGRAM) and report['cast']==sha(CAST)
    assert receipt['nex_sha256']==sha(nex) and report['receipt']==sha(path/'actor.json')
    photo=path/'subject.png'
    assert receipt['sha256']==sha(path/'subject.f32')
    assert sha(photo)==receipt['image_sha256']==report['image_sha256']
    try:
        f=fit(nex,photo,plan,plan['prompt'])
        geometry=dict(accepted=True,eyes=f['rig']['eyes'],face=f['boxes']['face'])
    except Reject as exc:
        geometry=dict(accepted=False,reason=str(exc))
    assert geometry==report['geometry']
    return dict(sha256=sha(photo),fit=geometry['accepted'],backend=receipt['backend'])


def check(nex,tmp,a):
    def cli(*args,fail=False):
        proc=subprocess.run([sys.executable,ROOT/'retrato','--nex',nex,*args],
                            capture_output=True,timeout=30)
        if fail:
            assert proc.returncode and b'Traceback' not in proc.stderr and not proc.stdout,proc
            return
        assert proc.returncode==0,proc
        return json.loads(proc.stdout)
    (tmp/'cast.json').write_bytes(CAST.read_bytes())
    rows=[(role,seed,description) for role,seed,description,*_ in json.loads(CAST.read_bytes())]
    rows+=[('adult man, blue cap',1,'adult man, blue cap'),('a'*98,1,'a'*98)]
    for role,seed,desc in rows:
        plan=cli(role)
        assert set(plan)=={'seed','width','height','steps','guidance','prompt','negative','regions'}
        assert (plan['width'],plan['height'],plan['guidance'],plan['regions'],plan['steps'])==(512,512,6.5,[],20)
        assert plan['seed']==seed and plan['prompt']=='natural color photograph, '+desc+', head and shoulders, direct gaze, diffuse daylight, 85mm lens'
        assert 'neon eyes' in plan['negative'] and len(plan['negative'])<=256
        (tmp/'person.txt').write_text(role)
        value=subprocess.check_output([nex,'interpret',PROGRAM],cwd=tmp,timeout=30)
        assert int(value)==seed and (tmp/'description.txt').read_text()==desc
        assert (tmp/'positive.txt').read_text()==plan['prompt']
        assert (tmp/'negative.txt').read_text()==plan['negative']
    assert cli('Inés','--seed','5957')==dict(cli('ines'),seed=5957)
    for bad in ('','  ','x'*99,'bad&','a>b','<','x\ny','café'):
        cli(bad,fail=True)
    out=tmp/'new'
    link=tmp/'link'
    link.symlink_to(tmp,target_is_directory=True)
    weights=tmp/'weights'
    weights.mkdir()
    for args in [('--cpu','19','-o',out),('--metal','20'),('-o',out),('--cpu','20','-o',tmp),
                 ('--cpu','20','-o',link/'new'),('--seed','0'),('--seed','2147483647'),
                 ('--cpu','20','-o',weights/'out'),('--cpu','20','--metal','20','-o',out)]:
        cli('eli','--weights',weights,*args,fail=True)
        assert not out.exists() and not (weights/'out').exists()
    summary=dict(plans=len(rows),rejected=17)
    if a.result:
        source=[a.person]+(['--seed',str(a.seed)] if a.seed is not None else [])
        summary['real']=audit(nex,a.result,cli(*source))
    return summary


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--result',type=Path)
    p.add_argument('--person',default='ines')
    p.add_argument('--seed',type=int)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(a.nex.resolve(),Path(tmp),a)))
