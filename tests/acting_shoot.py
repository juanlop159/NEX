"""Check Rueda plans, budget gates and an optional end-to-end movie bundle."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
LINE='izq19 duda der18 sonrie frente calma piano'


def read(file):
    assert file.is_file() and not file.is_symlink()
    return json.loads(file.read_bytes())


def digest(file):
    assert file.is_file() and not file.is_symlink()
    return hashlib.sha256(file.read_bytes()).hexdigest()


def cli(nex,*args,refuse=False):
    p=subprocess.run([sys.executable,ROOT/'rueda','--nex',nex,*args],
                     capture_output=True,timeout=30)
    if refuse:
        assert p.returncode==2 and not p.stdout and b'error:' in p.stderr and b'Traceback' not in p.stderr,args
    else:
        assert p.returncode==0,p.stderr
        return json.loads(p.stdout)


def plans(nex,tmp):
    check=runpy.run_path(str(ROOT/'rueda'))['require_fit']
    check(dict(accepted=True))
    for reason,token in [('no frontal face','frente'),('no eye pair','ojos'),('bad fit','ajustar')]:
        try:
            check(dict(accepted=False,reason=reason))
        except ValueError as exc:
            assert token in str(exc) and 'foto/subject.png' in str(exc)
        else:
            raise AssertionError('unfitted portrait passed')
    absent=tmp/'absent'
    args=['Nai',LINE,'--weights',absent]
    info=cli(nex,*args,'--volumen')
    compact=cli(nex,*args,'--cine')
    assert compact==cli(nex,*args,'--volumen','--iris')==dict(info,iris=True)
    assert not info['iris'] and not info['contour']
    assert cli(nex,*args,'--cine','--contorno')==dict(compact,contour=True)
    assert info['version']=='nex-shoot-plan/1' and info['unet']==58 and info['volume']
    assert info['seed']==4512 and info['subject']==json.loads((ROOT/'tools/beacon/cast.json').read_bytes())[1][2]
    shot=info['plan']
    assert shot['frames']==160 and shot['fps']==20 and shot['unet']==0 and shot['samples']==384000
    assert shot['turns']==[-19,18,0] and shot['beats']==[23,76,130] and shot['voice']==5
    place='cinema at night, blurred warm marquee lights'
    second=cli(nex,'adult man in blue coat','front calm pad long','--rain','--seed','321',
               '--place',place,'--side','-1')
    assert second['side']==-1 and second['rain'] and second['place']==place and not second['volume']
    assert second['seed']==321 and second['plan']['frames']==280 and second['plan']['samples']==672000
    assert not absent.exists()
    existing=tmp/'prior'
    existing.mkdir()
    (existing/'unrelated').write_text('keep')
    alias=tmp/'alias'
    alias.symlink_to(existing,target_is_directory=True)
    weights=tmp/'empty'
    weights.mkdir()
    fresh=tmp/'new'
    reject=[['','front calm piano'],['x'*99,LINE],['Nai','der21 duda piano'],[*args,'--place','x'],
            [*args,'--place','a&b'],[*args,'--seed','0'],[*args,'--side','2'],[*args,'--cpu','58'],
            [*args,'-o',fresh],[*args,'--cpu','57','-o',fresh],[*args,'--reanudar'],
            [*args,'--cpu','58','-o',fresh],
            ['Nai',LINE,'--cpu','58','--weights',weights,'-o',weights/'nested'],
            ['Nai',LINE,'--cpu','58','--weights',weights,'-o',existing],
            ['Nai',LINE,'--cpu','58','--weights',weights,'-o',alias/'nested'],
            ['Nai',LINE,'--cpu','0','--weights',weights,'-o',fresh],
            ['Nai',LINE,'--cpu','38','--weights',weights,'-o',existing,'--reanudar']]
    for case in reject:
        cli(nex,*case,refuse=True)
    assert not fresh.exists() and not list(weights.iterdir()) and list(existing.iterdir())==[existing/'unrelated']
    assert (existing/'unrelated').read_text()=='keep'
    return dict(plans=5,refusals=len(reject))


def audit(nex,out):
    src=read(out/'request.json')
    request=src['request']
    summary=read(out/'result.json')
    assert summary['version']=='nex-shoot/1' and summary['unet']==58 and summary['spent'] in (58,38,0)
    assert src['programs']['nex']==digest(nex) and src['launcher']==digest(ROOT/'rueda')
    assert summary['request']==digest(out/'request.json')
    foto,night,film=[out/s for s in ['foto','noche','toma']]
    assert summary['stages']=={p.name:digest(p/'result.json') for p in (foto,night,film)}
    face=read(foto/'result.json')
    actor=read(foto/'actor.json')
    loc=read(night/'result.json')
    take=read(film/'result.json')
    assert face['geometry']['accepted'] and face['version']=='nex-portrait/1'
    assert actor['nex_sha256']==digest(nex) and actor['source_sha256']==digest(ROOT/'tools/neural/portrait_cast.py')
    assert actor['image_sha256']==face['image_sha256']==digest(foto/'subject.png')
    assert actor['sha256']==digest(foto/'subject.f32') and actor['unet']==face['unet']==20
    assert actor['job']['prompt']=='natural color photograph, '+request['subject']+', head and shoulders, direct gaze, diffuse daylight, 85mm lens'
    assert request['seed']==actor['job']['seed'] and src['backend']==actor['backend']==take['backend']
    assert loc['version']=='nex-night-assets/1' and loc['production']==digest(night/'production.json')
    assert loc['parent']==face['receipt']==digest(foto/'actor.json')==take['parent']
    assert all(loc[k]==request[k] for k in ('place','rain','side','seed'))
    assert loc['programs']['nex']==digest(nex) and loc['programs']['launcher']==digest(ROOT/'nocturno')
    assert not loc['frames'] and loc['audio'] is None and loc['exports'] is None and loc['cue'] is None
    assert {f.name for f in night.iterdir()}=={'production.json','result.json','assets'}
    assert [(s['stage'],s['unet'],s['cached']) for s in loc['stages']]==[
        ('actor',20,True),('pose',18,False),('scene',20,False)]
    assert loc['unet']==38 and summary['unet']==loc['unet']+face['unet']
    assert take['programs']==src['programs'] and take['plan']==request['plan']
    assert bool(loc.get('contour'))==request['contour']
    assert bool(take['iris'])==request['iris']
    assert take['reflections'] and take['eyelid'] and bool(take['volume'])==request['volume']
    assert summary['frames']==len(take['frames']) and summary['reused']==len(take['reused'])
    assert summary['mp4']==digest(film/'film.mp4')
    verified=json.loads(subprocess.check_output([sys.executable,ROOT/'tests/acting_movie.py',nex,
                                                 night,request['plan']['line'],film],timeout=240))
    assert verified['mp4']==summary['mp4']
    return dict(unet=summary['unet'],spent=summary['spent'],prepared_frames=0,film=verified)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--result',type=Path)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as td:
        report=plans(a.nex.resolve(),Path(td))
    if a.result:
        report['shoot']=audit(a.nex.resolve(),a.result.resolve())
    print(json.dumps(report,separators=(',',':')))
