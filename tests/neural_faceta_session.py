"""Validate the one-command night workflow, including bank and finish provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from neural_vigia_delivery import audit as check_take
from neural_vigia_light import audit as check_light

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'tools/neural'


def sha(path):
    assert path.is_file() and not path.is_symlink()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(argv,exe,tmp,reject=None):
    p=subprocess.run([sys.executable,'-B',ROOT/argv[0],*argv[1:],'--nex',exe],
                     cwd=tmp,timeout=180,text=True,capture_output=True)
    if reject:
        assert p.returncode==2 and not p.stdout and reject in p.stderr,p.stderr
        return
    assert not p.returncode,p.stderr
    return p.stdout.strip()


def plans(exe,tokens):
    with tempfile.TemporaryDirectory(prefix='faceta-plan-') as work:
        tmp=Path(work)
        def plan(*args):
            return json.loads(call(['vigia',*args],exe,tmp))
        base=plan('Eli','muelle')
        assert plan('Eli','muelle','-n')==dict(base,detail=True,night=-1)
        assert plan('Eli','muelle','-d')==dict(base,detail=True)
        assert plan('Eli','muelle','-dq','-f0,41')['frames']==[0,41]
        assert plan('Luz','anden','-nq','--seed','5957')['night']==1
        assert plan('Eli','muelle','-nq','--side','1')['night']==1
        assert plan('Eli','muelle','-nq','--side','0')['night']==1
        assert plan('Eli en el muelle oye una campana a la derecha y vuelve','-n')==dict(base,detail=True,night=-1)
        for args,reason in ((['-n','--bank-only'],'full take'),(['-n','-f0'],'full take'),
                            (['-d','--bank-only'],'bank-only'),(['-n','-m0','-o','out'],'exactly 70')):
            call(['vigia','Eli','muelle',*args],exe,tmp,reason)
        assert not list(tmp.iterdir())
    result=dict(plans=7,rejected=4)
    if tokens:
        import tiktoken
        enc=tiktoken.get_encoding('o200k_base')
        commands=['./vigia Eli muelle -d -m70 -o clip/take && ./faro clip/take --rim clip/take -s -1 -o clip/night',
                  './vigia Eli muelle -n -m70 -o clip']
        # Both examples assume an empty parent directory. The manual form
        # needs clip/ to exist. The single command creates its own folder.
        result.update(tokenizer=enc.name,version=tiktoken.__version__,
                      input_tokens={s:len(enc.encode(s)) for s in commands})
    return result


def check_session(exe,session,bank):
    raw=session/'take'
    night=session/'night'
    bank=bank or raw
    d=json.loads((raw/'take.json').read_text())
    light=json.loads((night/'light.json').read_text())
    meta=json.loads((bank/'bank.json').read_text())
    assert d['detail'] is True and light['side']==(-1 if meta['side']<0 else 1)
    rim=light['rim']
    assert rim['bank']==d['bank']==sha(bank/'bank.json')
    assert rim['mask']==meta['files']['component.png']==sha(bank/'component.png')
    assert rim['sources']=={name:sha(HERE/name) for name in ('faceta_rim.py','faceta_rim.nex')}
    assert set(rim['sides'])=={'left','right'}
    assert ('penumbra' in d)==('panel' in light)
    original=check_take(raw,exe,bank)
    finish=check_light(exe,raw,night)
    with tempfile.TemporaryDirectory(prefix='faceta-pair-') as work:
        tmp=Path(work)
        test=tmp/'preview'
        argv=['faro',raw,'--rim',bank,'-s',str(light['side']),'-f0,12,41,79','-o',test]
        if 'panel' in light:
            argv.append('-p')
        call(argv,exe,tmp)
        proof=json.loads((test/'light.json').read_text())
        assert proof['rim']==rim and proof['preview'] and not (test/'film.mp4').exists()
        for i in (0,12,41,79):
            name=f'frame_{i:03}.png'
            assert sha(test/name)==sha(night/name)
        other=tmp/'wrong'
        other.mkdir()
        (other/'bank.json').write_text('{}')
        for token in ('bank','mask'):
            call(['faro',raw,'--rim',other,'-f0','-o',tmp/'bad'],exe,tmp,'wrong rim '+token)
            assert not (tmp/'bad').exists()
            if token=='bank':
                (other/'bank.json').write_bytes((bank/'bank.json').read_bytes())
                (other/'component.png').write_bytes(b'wrong mask')
    return dict(take=original,finish=finish,checked_preview=4,refusals=2,rim=rim['sides'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--session',type=Path)
    p.add_argument('--bank',type=Path)
    p.add_argument('--tokens',action='store_true')
    a=p.parse_args()
    if not __debug__ or a.bank and not a.session or a.session and a.tokens:
        p.error('enable assertions and select either plan or session checks')
    exe=a.nex.resolve()
    if a.session:
        result=check_session(exe,a.session.resolve(),a.bank.resolve() if a.bank else None)
    else:
        result=plans(exe,a.tokens)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
