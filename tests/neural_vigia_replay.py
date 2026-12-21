"""Try actual CLI plans, rejection paths and a decoder-only replay with no diffusion weights."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/neural'))
from vigia_replay import load_bank


def plans(nex, tmp):
    def run(*args, error=None):
        job = subprocess.run([sys.executable,'-B',ROOT/'vigia',*args,'--nex',nex,
                              '--weights',tmp/'missing'],cwd=tmp,timeout=60,
                             capture_output=True,text=True)
        if error:
            assert job.returncode==2 and not job.stdout and error in job.stderr,job.stderr
            return
        job.check_returncode()
        return json.loads(job.stdout)

    plan = run('Eli','muelle')
    assert plan['unet']==70 and plan['seeds']==[2654,8143] and plan['cue']==6
    pre = run('Eli','muelle','-r','actor','-t18','-y-12','-f0,12,79')
    assert pre['unet']==54 and pre['yaw']==-12 and pre['blink']==24 and pre['frames']==[0,12,79]
    problems = [
        (['-m69','-o','clip'],'exactly 70'),(['-r','actor','-m70','-o','clip'],'exactly 54'),
        (['-m70','-o','clip'],'expected weights'),(['-y13'],'invalid yaw'),(['-y-13'],'invalid yaw'),
        (['-y0'],'invalid yaw'),(['-t1'],'invalid yaw'),(['-t19'],'invalid yaw'),
        (['-f80'],'invalid samples'),(['-f3,3'],'invalid samples'),(['-f5,2'],'invalid samples'),
        (['--control','--bank-only'],'bank-only'),(['-k','actor'],'a replay cannot'),
        (['-o','clip'],'exactly 70'),(['-m70','-c70','-o','clip'],'not allowed')]
    for argv, message in problems:
        run('Eli','muelle',*argv,error=message)
    run('-k','actor','-m1','-o','clip',error='exactly 0')
    run('-k','actor','-r','another',error='a replay cannot')
    assert not list(tmp.iterdir())
    return dict(positive=2,rejected=len(problems)+2)


def source(bank,nex,folder,tmp):
    """Recompute the actual latent transform when the original prefix is present."""
    from dupla import fingerprint
    from orilla_state import replay
    from penumbra_zoom import transform
    meta,_,_=load_bank(bank,nex)
    states=replay(folder,meta['actor'])
    original=fingerprint(states)
    assert original==meta['camera']['original']
    proof=meta['camera']['zoom']
    if proof is not None:
        states,observed=transform(nex,tmp,states,proof['face'])
        assert observed==proof
    assert fingerprint(states)==meta['prefix']
    return dict(original=original,result=meta['prefix'],zoomed=proof is not None)


def broken(bank,nex,tmp):
    meta,_,keys = load_bank(bank,nex)
    # A separate fixture, never edit the producer's bank.
    tmp.mkdir()
    for name in meta['files']:
        shutil.copyfile(bank/name,tmp/name)
    path = tmp/'poses.f32'
    raw = path.read_bytes()
    report = []

    def reject(label, change=None, blob=raw, linked=False):
        data = copy.deepcopy(meta)
        if change:
            change(data)
        (tmp/'bank.json').write_text(json.dumps(data))
        if not linked:
            path.write_bytes(blob)
        try:
            load_bank(tmp,nex)
        except ValueError:
            report.append(label)
        else:
            raise AssertionError('accepted '+label)

    reject('length',blob=raw[:-1])
    reject('bit',blob=raw[:-1]+bytes([raw[-1]^1]))
    reject('backend',lambda d:d.update(backend='other'))
    reject('mode',lambda d:d.update(mode='other'))
    reject('source',lambda d:d['sources'].clear())
    reject('wrong executable',lambda d:d.update(nex='0'*64))
    reject('unknown bank version',lambda d:d.update(version='nex-vigia-bank/999'))
    if 'camera' in meta:
        reject('version downgrade',lambda d:d.update(version='nex-vigia-bank/1'))
        reject('wrong prefix',lambda d:d['camera'].update(original='0'*64))
        trace=meta['scene']['trace']
        reject('wrong clock',lambda d:d['scene']['trace'].reverse())
        reject('wrong context',lambda d:d['scene']['trace'][7].update(context=3-trace[7]['context']))
        reject('wrong blend',lambda d:d['scene']['trace'][7].update(projection=1-trace[7]['projection']))
        reject('late change',lambda d:d['scene']['trace'][-1].update(state='0'*64))
        if meta['camera']['zoom']:
            reject('wrong projection',lambda d:d['camera']['zoom'].update(kernel='0'*64))
            reject('wrong face',lambda d:d['camera']['zoom']['face'].__setitem__(0,0))
            reject('wrong image',lambda d:d['files'].update({'wide.png':'0'*64}))
    else:
        reject('unversioned camera',lambda d:d.update(camera={}))
    reject('actor',lambda d:d['specs'][0].update(seed=-1))
    reject('eye',lambda d:d['eye'].__setitem__(1,0))
    reject('lost refinement',lambda d:d['poses'][0]['states'].pop())
    reject('wrong pose',lambda d:d['poses'].reverse())
    reject('wrong eyelids',lambda d:d['lids'].update(sha256='0'*64))
    reject('missing calls',lambda d:d.update(unet=0))
    bad = keys.copy()
    bad[0,0,0,0]=np.nan
    reject('nan',lambda d:d['files'].update({'poses.f32':hashlib.sha256(bad.tobytes()).hexdigest()}),
           bad.tobytes())
    path.rename(tmp/'moved.f32')
    path.symlink_to(bank.resolve()/'poses.f32')
    reject('link',linked=True)
    return report


def replay(bank, nex, weights, folder, tmp):
    meta,_,keys = load_bank(bank,nex)
    single = tmp/'decoder'
    single.mkdir()
    name = 'taesd_decoder.safetensors'
    shutil.copyfile(weights/name,single/name)
    assert list(single.iterdir())==[single/name]
    # A normal process with only the decoder available. Retiming is allowed.
    engine = {'cpu':'-c0','metal':'-m0','cuda':'-g0'}[meta['backend']]
    cmd=[sys.executable,'-B',ROOT/'vigia','-k',bank,engine,'-f0,12,36,79','--nex',nex,
         '--weights',single,'-o',folder]
    subprocess.run(cmd,check=True,stdout=subprocess.PIPE,timeout=180)
    take = json.loads((folder/'take.json').read_text())
    assert take['unet']==0 and take['preview'] and not (folder/'film.mp4').exists()
    assert [row['tick'] for row in take['records']]==[0,12,36,79]
    return dict(bank_bytes=keys.nbytes,decoder_bytes=(single/name).stat().st_size,unet=0,
                frames=[row['png'] for row in take['records']])


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--bank',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--prefix',type=Path,help='verify camera states against this original prefix')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.prefix and not a.bank:
        p.error('supply --bank with --prefix')
    if bool(a.out)!=bool(a.weights) or (a.out and not a.bank):
        p.error('supply --bank --weights --out to check decoder-only replay')
    with tempfile.TemporaryDirectory(prefix='vigia-check-') as work:
        tmp=Path(work)
        d=dict(plans=plans(a.nex.resolve(),tmp))
        if a.bank:
            d['rejected']=broken(a.bank,a.nex,tmp/'altered')
        if a.prefix:
            d['source']=source(a.bank,a.nex.resolve(),a.prefix,tmp)
        if a.out:
            d['preview']=replay(a.bank,a.nex,a.weights,a.out,tmp)
        print(json.dumps(d))
