"""Location and lighting budgets, provenance and optional token counts. Never render."""
import argparse
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
TOOL=ROOT/'ajusta'
location_plan=runpy.run_path(str(TOOL))['location_plan']
from performance import compile_take,digest,manifest

LINE='izq15 duda der12 alerta frente calma pad'
COAST='rocky coast, distant white lighthouse on cliff, moonlit ocean'


def plans(nex):
    base=dict(place='pier at night',side=1,rain=False,seed=2654)
    req=dict(contour=True,volume=True,iris=True,plan=dict(line=LINE))
    def plan(**options):
        args=dict(lugar=None,side=None,rain=False,contorno=False,foto=None,
                  out=None,backend=None,reanudar=False)
        args.update(options)
        return location_plan(SimpleNamespace(**args),nex,base,req,'metal')
    shot=dict(backend='metal',out='take')
    coast=plan(lugar=COAST,rain=True,side=-1)
    assert coast['plan']==compile_take(nex,LINE,-1,2654,True)[0]
    assert coast['unet']==20 and coast['contour'] and coast['iris'] and coast['volume']
    assert coast==plan(lugar=COAST,rain=True,side=-1,metal=20,**shot)
    assert coast==plan(lugar=COAST,rain=True,side=-1,metal=0,reanudar=True,**shot)
    light=plan(side=-1,metal=0,**shot)
    assert light['plan']==compile_take(nex,LINE,-1,2654,False)[0]
    assert light['unet']==0 and light['place']==base['place'] and light['contour']
    assert plan(rain=True)['unet']==0
    req['contour']=False
    assert plan(contorno=True)['unet']==20
    bad=[{},dict(side=1),dict(lugar=base['place']),dict(lugar=' '),dict(lugar='<'*3),
         dict(lugar='café'),dict(lugar='a'*65),dict(lugar=COAST,foto='2'),
         dict(lugar=COAST,backend='metal',metal=20),dict(lugar=COAST,out='new'),
         dict(lugar=COAST,metal=0,**shot),dict(side=-1,metal=20,**shot),
         dict(side=-1,backend='cpu',cpu=0,out='take'),dict(contorno=True,side=-1,metal=0,**shot),
         dict(lugar=COAST,reanudar=True),dict(lugar=COAST,reanudar=True,metal=20,**shot)]
    for case in bad:
        try:
            plan(**case)
        except ValueError:
            continue
        raise AssertionError(case)
    return dict(plans=6,refusals=len(bad))


def shot(nex,src):
    def call(*args,refuse=False):
        p=subprocess.run([sys.executable,TOOL,'--nex',nex,*args],capture_output=True,timeout=60)
        if refuse:
            assert p.returncode==2 and not p.stdout and b'error:' in p.stderr and b'Traceback' not in p.stderr,p
        else:
            assert p.returncode==0 and not p.stderr,p
            return json.loads(p.stdout)
    bound=manifest(src/'request.json')
    req=bound['request']
    side=-req['side']
    place=COAST if req['place']!=COAST else 'desert cliff at dusk'
    light=call(src,'--side',str(side))
    coast=call(src,'--lugar',place,'--side',str(side),'--rain')
    for p,rain,cost,location in ((light,req['rain'],0,req['place']),(coast,True,20,place)):
        assert p['version']=='nex-location-plan/1' and p['backend']==bound['backend']
        assert p['unet']==cost and p['place']==location and p['side']==side and p['rain']==rain
        assert all(p[k]==req[k] for k in ('contour','iris','volume'))
        assert p['plan']==compile_take(nex,req['plan']['line'],side,req['seed'],rain)[0]
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        link=tmp/'alias'
        link.symlink_to(src,target_is_directory=True)
        new=tmp/'new'
        change=('--lugar',place)
        rejects=[(src,'piano',*change),(src,*change,'--metal','20'),(link,*change),
                 (src,*change,'-o',tmp),(src,*change,'-o',src/'inside'),(src,*change,'-o',link/'alias'),
                 (src,*change,'-o',new),(src,*change,'--'+bound['backend'],'0','-o',new),
                 (src,*change,'--reanudar','--'+bound['backend'],'0','-o',tmp)]
        for case in rejects:
            call(*case,refuse=True)
        assert not new.exists()
    return dict(plans=2,refusals=len(rejects))


def verify(nex,src,out):
    bound=manifest(src/'request.json')
    req=bound['request']
    stamp=manifest(out/'request.json')
    report=manifest(out/'result.json')
    p=stamp['plan']
    assert stamp['source']==digest(src/'result.json') and stamp['renderer']==bound['programs']
    assert report['version']=='nex-location/1' and report['request']==digest(out/'request.json')
    assert report['stages']=={name:digest(out/name/'result.json') for name in ('noche','toma')}
    before,after=[manifest(d/'noche/result.json') for d in (src,out)]
    assert before['parent']==after['parent'] and before['seed']==after['seed']
    assert all(after[k]==p[k] for k in ('side','place','rain'))
    assert bool(after.get('contour')) is p['contour'] and (not req['contour'] or p['contour'])
    cost=20 if p['place']!=req['place'] or p['contour']!=req['contour'] else 0
    assert report['unet']==p['unet']==after['unet']==cost and report['spent'] in (0,cost)
    assert [s['cached'] for s in after['stages']]==[True,True,cost==0]
    for i in range(2 if cost else 3):
        assert before['stages'][i]['receipt']==after['stages'][i]['receipt']
    files=['actor/subject.f32','pose/closed.f32']+([] if cost else ['scene/scene.f32'])
    for item in files:
        assert digest(src/'noche/assets'/item)==digest(out/'noche/assets'/item)
    movie=manifest(out/'toma/result.json')
    assert movie['backend']==bound['backend']==p['backend'] and movie['parent']==before['parent']
    assert movie['source']==digest(out/'noche/result.json')==manifest(out/'cache/identity.json')['source']
    assert movie['plan']==p['plan']==compile_take(nex,req['plan']['line'],p['side'],req['seed'],p['rain'])[0]
    assert report['frames']==len(movie['frames'])==req['plan']['frames']
    assert movie['reflections'] and movie['eyelid'] and not movie['preview']
    assert all(bool(movie[k]) is req[k] for k in ('volume','iris'))
    assert report['mp4']==movie['exports']['film.mp4']==digest(out/'toma/film.mp4')
    return dict(unet=cost,frames=report['frames'],reused=report['reused'],mp4=report['mp4'])


def tokens():
    import tiktoken
    codec=tiktoken.get_encoding('o200k_base')
    rows=[]
    # The source was shot with --cine --contorno, side 1 and no rain.
    for out,cost in (('costa','20'),('luz','0')):
        mode=['--side','-1']+(['--rain'] if cost=='20' else [])
        night=out+'/noche'
        prepare=['./nocturno','rodaje/noche','--metal',cost,'--preparar',*mode]
        edit=['./ajusta','rodaje',*mode]
        if cost=='20':
            prepare+=['--place',COAST,'--contorno']
            edit+=['--lugar',COAST]
        direct=['./dirige',night,LINE,'--cine','--cache',out+'/cache','-o',out+'/toma']
        full='mkdir '+out+' && '+shlex.join(prepare+['-o',night])+' && '+shlex.join(direct)
        short=shlex.join(edit+['--metal',cost,'-o',out])
        a,b=[len(codec.encode_ordinary(s)) for s in (full,short)]
        assert b<a
        rows.append(dict(expanded=full,edit=short,before=a,after=b,saved_pct=round(100*(a-b)/a,1)))
    return dict(encoding='o200k_base',scope='command text',cases=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--tokens',action='store_true')
    parser.add_argument('--result',type=Path)
    parser.add_argument('--check',type=Path,nargs=2,metavar=('SHOOT','EDIT'))
    args=parser.parse_args()
    nex=args.nex.resolve()
    result=plans(nex)
    if args.tokens:
        result['tokens']=tokens()
    if args.result:
        result['shoot']=shot(nex,args.result.resolve())
    if args.check:
        result['check']=verify(nex,*args.check)
    print(json.dumps(result,separators=(',',':')))
