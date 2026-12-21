"""Analytic NEX light, eyelid, camera and command checks. No model downloads."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

import numpy as np

from neural_faceta_session import call, ROOT, HERE
sys.path.insert(0,str(HERE))
from penumbra_zoom import kernel,transform


def checks(exe,tmp):
    faro=runpy.run_path(str(ROOT/'faro'))
    table=faro['response'](exe,tmp)
    q=np.clip((np.linspace(0,1,len(table))-.37)/.30,0,1)
    expected=.12+.76*(6*q**5-15*q**4+10*q**3)
    np.testing.assert_allclose(table,expected,atol=5e-8,rtol=0)
    for weight in (0., .375, 1.):
        w=np.full_like(table,weight)
        result=faro['exposure'](w,w*np.linspace(0,1,len(w),dtype='f'),table)
        np.testing.assert_allclose(result,weight*expected,atol=1.e-7,rtol=0)

    def run(script,*args,fail=False):
        p=subprocess.run([exe,'run',HERE/('penumbra_'+script+'.nex'),*map(str,args)],
                         cwd=tmp,capture_output=True,timeout=40)
        if fail:
            assert p.returncode and b'assertion failed' in p.stderr
            return
        p.check_returncode()
        return [np.fromstring(row[1:-1],sep=' ') for row in p.stdout.splitlines()]

    lines=np.full((2,41),147,dtype='uint8')
    lines[0,8+7]=45
    lines[1,8+18]=45
    path=tmp/'fold.u8'
    path.write_bytes(lines.tobytes())
    a,b=run('fold')
    assert a[0]==.875 and a[2]==a[3]==0 and b[0]==2.25 and b[2]==1.27 and b[3]==1
    lines[0,:]=120
    lines[1,:19]=200
    lines[1,19:]=60
    path.write_bytes(lines.tobytes())
    assert all(row[2]==row[3]==0 for row in run('fold'))
    path.write_bytes(b'X')
    run('fold',fail=True)
    for n in (10,88.5,8193):
        run('light',n,fail=True)

    for box in [(0,128,160),(200,475,160),(150,185,139),(256,220,248)]:
        run('zoom',*box,fail=True)
    # A ramp reproduces the sampled coordinate in the interior. At a clamped
    # edge add the missing ramp contribution of each repeated endpoint.
    y,x=np.indices((64,64),dtype='f')
    pair=np.stack([x,y,x+y,np.ones_like(x)],axis=-1)
    src=np.broadcast_to(pair,(16,2,64,64,4)).copy()
    src[:,1]+=100
    for box in [(235,165,165,72),(75,425,145,53),(340,303,242,36)]:
        applied,proof=transform(exe,tmp,src,box)
        scale=min(1.75,264/box[2])
        z=applied[0,0]
        for i,(center,goal,grid) in enumerate(zip(box[:2],(256,216),(x,y))):
            left=np.clip(center-goal/scale,0,512-512/scale)
            trajectory=(left+(grid+.5)*8/scale)/8-.5
            # Independent cubic basis via the Hermite endpoint slopes.
            lo=np.floor(trajectory)
            t=trajectory-lo
            endpoint=lambda offset: np.clip(lo+offset,0,63)
            p0,p1=endpoint(0),endpoint(1)
            m0=.5*(p1-endpoint(-1))
            m1=.5*(endpoint(2)-p0)
            expected=p0+(p1-p0)*t*t*(3-2*t)+t*(1-t)*((1-t)*m0-t*m1)
            np.testing.assert_allclose(z[...,i],expected,rtol=0,atol=2e-5)
        np.testing.assert_allclose(applied[:,1]-applied[:,0],100,atol=7.e-5,rtol=0)
        assert proof['source']!=proof['result'] and kernel(exe,tmp,box).shape==(128,64)
    return dict(phases=len(table),coverage=3,profiles=4,planes=3,rejected=8)


def plans(exe,tmp):
    def plan(*args):
        return json.loads(call(['vigia',*args],exe,tmp))
    english='Nai under the lanterns hears a bell on the left and turns back early.'
    spanish='Nai bajo los faroles oye una campana a la izquierda y vuelve pronto'
    opts=['Nai','faroles','-y-6','-t2']
    a=plan(*opts,'-pax')
    assert a==plan(english,'-pax')==plan(spanish,'-pax')
    assert a['close'] and a['penumbra'] and a['audit'] and a['detail']
    assert a['night']==1 and a['blink']==8 and a['unet']==70
    assert a['actor']!=plan(*opts,'-pa')['actor']
    assert a['seeds']==plan(*opts)['seeds']
    assert plan(*opts,'-px','-r','temp')['unet']==54
    assert plan('Eli','muelle','-p','-f0,12')['frames']==[0,12]
    assert plan('Eli','muelle','-an')['audit']
    for cmd,reason in [
        (['Eli','muelle','-a'],'two movies'),(['Eli','muelle','-ap','-f0'],'two movies'),
        (['Eli','muelle','-pn'],'choose penumbra'),(['-k','x','-px'],'replay'),
        (['Eli','muelle','-p','--bank-only'],'choose penumbra'),
        ([spanish.replace('bajo los','en el')],'unsupported cue'),
        ([english.replace('under','at')],'unsupported cue'),
        ([spanish+' luego'],'unsupported cue')]:
        call(['vigia',*cmd],exe,tmp,reason)
    assert not list(tmp.iterdir())
    return dict(equivalent=3,rejected=8)


def tokens(path):
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    body=path.read_text().strip()
    summary=path.with_suffix('.log').read_text().strip()
    assert json.loads(body)['take']['bank_checked'] and summary.endswith('night/film.mp4 audit.json')
    long='./vigia Nai faroles -px -y-6 -t2 -m70 -o clip && python3 tests/neural_faceta_session.py bin/nex-darwin-arm64 --session clip'
    short='./vigia Nai faroles -pax -y-6 -t2 -m70 -o clip'
    return dict(tokenizer=enc.name,version=tiktoken.__version__,
                input_tokens={cmd:len(enc.encode(cmd)) for cmd in (long,short)},
                report_tokens=len(enc.encode(body)),receipt_tokens=len(enc.encode(summary)),
                receipt=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--tokens',type=Path,help='audit.json plus its actual stdout in audit.log')
    a=p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    with tempfile.TemporaryDirectory(prefix='penumbra-check-') as d:
        result=dict(plans=plans(a.nex.resolve(),Path(d)),fields=checks(a.nex.resolve(),Path(d)))
    if a.tokens:
        result['tokens']=tokens(a.tokens)
    print(json.dumps(result,allow_nan=False))
