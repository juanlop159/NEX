"""Exercise local direction edits on both NEX engines without rendering."""
import argparse
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
TOOL=ROOT/'ajusta'
revise=runpy.run_path(str(TOOL))['revise']
from performance import compile_take,program

LINE='izq15 duda der12 alerta frente calma pad'
LONG='left14 doubtx2 front calm right15 smile piano long'
CASES=[
    (LINE,'piano','izq15 duda der12 alerta frente calma piano'),
    (LINE,'1 der14 duda','der14 duda der12 alerta frente calma pad'),
    (LINE,' 3 front smile ','izq15 duda der12 alerta front smile pad'),
    (LONG,'pluck','left14 doubtx2 front calm right15 smile pluck long'),
    (LONG,'2 der8 alerta','left14 doubtx2 der8 alerta right15 smile piano long'),
]
BAD=['','a'*49,'1\nizq10 calma','0 frente calma','01 frente calma','-1 der2 alerta',
     '4 der1 duda','1 der10','1 der10 duda largo','piano largo','pad','1 izq15 duda',
     'original','café','1 der21 calma','1 frente nada','1 der2 dudax9']


def deltas(nex):
    for mode in ('run','interpret'):
        for line,change,expected in CASES:
            assert revise(nex,line,change,mode)==expected
            assert program(nex,expected,mode)==program(nex,expected)
        for change in BAD:
            try:
                program(nex,revise(nex,LINE,change,mode),mode)
            except ValueError:
                continue
            raise AssertionError(change)
    return dict(engines=2,edits_per_engine=len(CASES),refusals_per_engine=len(BAD))


def shot(nex,source,tmp):
    def call(*args,refuse=False):
        p=subprocess.run([sys.executable,TOOL,'--nex',nex,*args],capture_output=True,timeout=45)
        if refuse:
            assert p.returncode==2 and not p.stdout and b'error:' in p.stderr and b'Traceback' not in p.stderr,p
        else:
            assert p.returncode==0 and not p.stderr,p
            return json.loads(p.stdout)
    req=json.loads((source/'request.json').read_bytes())['request']
    original=req['plan']['line']
    words=original.split()
    i=-2 if words[-1] in ('long','largo') else -1
    voice='pad' if words[i]=='piano' else 'piano'
    angle='der14' if words[0]!='der14' else 'izq14'
    checks=[(voice,words[:i]+[voice]+words[len(words)+i+1:]),
            ('1 '+angle+' duda',[angle,'duda']+words[2:])]
    for delta,expected in checks:
        plan=compile_take(nex,' '.join(expected),req['side'],req['seed'],req['rain'])[0]
        assert call(source,delta)==plan and plan['unet']==0
    link=tmp/'alias'
    link.symlink_to(source,target_is_directory=True)
    existing=tmp/'existing'
    existing.mkdir()
    rejects=[(source,voice,'--foto','1'),(link,voice),(source,voice,'-o',existing),
             (source,voice,'-o',source/'nested'),(source,voice,'-o',link/'escape'),
             (source,voice,'--nex',link/'host'),(source,'1 der21 duda')]
    for args in rejects:
        call(*args,refuse=True)
    assert not (source/'nested').exists() and not (source/'escape').exists()
    return dict(edits=len(checks),refusals=len(rejects),source=original)


def tokens():
    import tiktoken
    codec=tiktoken.get_encoding('o200k_base')
    rows=[]
    for (_,change,expanded),out in zip(CASES[:2],('musica','cambio'),strict=True):
        long=['./dirige','rodaje/noche',expanded,'--cine','--cache','rodaje/cache','-o',out]
        short=['./ajusta','rodaje',change,'-o',out]
        commands=[shlex.join(cmd) for cmd in (long,short)]
        a,b=[len(codec.encode_ordinary(text)) for text in commands]
        assert b<a
        rows.append(dict(commands=commands,tokens=[a,b],saved_percent=round(100*(a-b)/a,1)))
    return dict(codec=codec.name,tiktoken=tiktoken.__version__,examples=rows)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--result',type=Path)
    p.add_argument('--tokens',action='store_true')
    args=p.parse_args()
    nex=args.nex.resolve()
    result=deltas(nex)
    if args.result:
        with tempfile.TemporaryDirectory() as td:
            result['shoot']=shot(nex,args.result.resolve(),Path(td))
    if args.tokens:
        result['tokens']=tokens()
    print(json.dumps(result,separators=(',',':')))
