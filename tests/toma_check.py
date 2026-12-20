"""No-spend CLI and resume tests. Optionally audit one actual full Toma job."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def cli(nex,tmp):
    def check(*args,ok=False):
        before=set(tmp.rglob('*'))
        p=subprocess.run([ROOT/'toma',*args,'--nex',nex],cwd=tmp,timeout=30,capture_output=True)
        assert (p.returncode==0)==ok and b'Traceback' not in p.stderr,p
        assert before==set(tmp.rglob('*')),args
        return json.loads(p.stdout) if ok else p.stderr
    line='Nai Eli tren'
    assert check(line,ok=True)==dict(pair=['nai','eli'],frames=280,max_unet=292)
    assert check('Ciro Nai muelle cuerdas+pulso','--new','adult man with short hair','--seed','22',
                 ok=True)==dict(pair=['ciro','nai'],frames=280,max_unet=358)
    assert b'insufficient budget' in check(line,'-o','film','--cpu','291')
    assert b'expected verified decoder' in check(line,'-o','film','--cpu','292','--weights','missing')
    for opts in [['-o','film'],['--new','existing'],['--seed','2'],['--cache','x','--weights','x/model'],
                 ['--pause','43'],['--resume'],['--cpu','-1'],['--cpu','2','--metal','3'],
                 ['-o','film','--cpu','292','--pause','280'],['-o','film','--cpu','292','--pause','0'],
                 ['-o','film','--cpu','292','--cache','film/cache'],
                 ['-o','film','--cpu','292','--weights','film']]:
        check(line,*opts)
    (tmp/'nested').symlink_to(tmp,target_is_directory=True)
    check(line,'--cache','nested/cache')
    check(line,'--cpu','292','-o','nested/new')
    (tmp/'occupied').mkdir()
    check(line,'--cpu','292','-o','occupied')
    print('PASS two plans, budgets and path guards, no persistent files created by the CLI')


def routing(nex,root):
    # Stub only stage I/O here so a checkout without weights can exercise the
    # wrapper. The optional job test below verifies real output independently.
    render=runpy.run_path(str(ROOT/'toma'))['render']
    pair=['nai','eli']
    take=dict(job=dict(pair=pair))
    request=dict(person=None,nex=sha(nex),take=take)
    a=SimpleNamespace(nex=nex,cache=root/'cast',weights=root/'weights',out=root,line='Nai Eli tren',
                      pause=43,backend='cpu',steps=292,master=True)
    control=root/'scene/control/result.json'
    final=root/'scene/final/result.json'
    done=root/'turn/result.json'
    def write(path,identity):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(identity=identity,runs=[dict(unet=151)])))
    base=dict(take=take,nex=sha(nex),casting=dict(person=None),backend='cpu')
    calls=[]
    def stage(name,*args):
        calls.append(name)
        if name=='lumen':
            assert '--cpu' in args and args[args.index('--cpu')+1]==292
            write(control,base)
            write(final,dict(base,lumen=dict(actor='nai',source=sha(control))))
            return dict(unet=151)
        if name=='noche':
            if '--pause' in args:
                assert '--resume' not in args
                done.parent.mkdir()
                return dict(paused=43,unet=0)
            assert '--resume' in args
            proof=dict(version='nex-night/1',nex=sha(nex),control=sha(control),source=sha(final))
            write(done,dict(json.loads(final.read_bytes())['identity'],continuity=proof))
            return dict(unet=0)
        assert name=='entrega' and '--master' in args and done.exists()
        return dict(files=10,unet=0)
    with patch.dict(render.__globals__,stage=stage):
        assert render(a,request)==dict(paused=43,unet=151)
        a.pause=None
        assert render(a,request)==dict(files=10,unet=151)
        assert calls==['lumen','noche','noche','entrega']
        def reject():
            try:
                render(a,request)
            except ValueError:
                return
            raise AssertionError('accepted damaged or completed job')
        write(control,dict(base,backend='metal'))
        reject()
        write(control,base)
        doc=json.loads(done.read_bytes())
        doc['identity']['continuity']['source']='0'*64
        write(done,doc['identity'])
        reject()
        (root/'kit').mkdir()
        reject()
        assert len(calls)==4
    print('PASS stubbed stage routing, resume skips generation, foreign receipts rejected')


def audit(nex,job):
    from toma_tokens import proof
    def read(path):
        return json.loads(path.read_bytes())
    req=read(job/'request.json')
    assert req['version']=='nex-toma/1' and req['nex']==sha(nex)
    assert req['sources']=={name:sha(ROOT/name) for name in ('toma','lumen','noche','entrega')}
    control=job/'scene/control/result.json'
    final=job/'scene/final/result.json'
    turn=job/'turn/result.json'
    source=read(control)
    assert source['identity']['nex']==sha(nex) and source['identity']['backend']==req['backend']
    assert source['identity']['take']==req['take'] and source['identity']['casting']['person']==req['person']
    assert read(final)['identity']['lumen']['source']==sha(control)
    stamp=read(turn)['identity']['continuity']
    assert stamp['version']=='nex-night/1' and stamp['source']==sha(final) and stamp['control']==sha(control)
    assert stamp['nex']==sha(nex) and stamp['driver']==sha(ROOT/'noche')
    for name in ('scatter.nex','night.py','socket.nex','continuity.py'):
        assert stamp['optics'][name]==sha(ROOT/'tools/lumen'/name)
    count=sum(r['unet'] for r in source['runs'])
    assert 0<=count<=req['budget']
    for path in (final,turn):
        doc=read(path)
        assert sum(r['count'] for r in doc['runs'])==280 and all(r['unet']==0 for r in doc['runs'])
    checked=proof(job,req['master'],warm=False)
    assert len(checked['photos'])==4 and checked['nex']==sha(nex)
    print('PASS real take',count,'U-Net steps, 840 PNG,',len(checked['media']),'media files')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--job',type=Path)
    a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        cli(a.nex.resolve(),Path(tmp))
        routing(a.nex.resolve(),Path(tmp))
    if a.job:
        audit(a.nex.resolve(),a.job)
