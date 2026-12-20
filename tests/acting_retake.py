"""Check short-form retakes, receipt checks and still-only camera restrictions."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def cli(*args,fail=False):
    p=subprocess.run([sys.executable,ROOT/args[0],*args[1:]],capture_output=True,timeout=60)
    if fail:
        assert p.returncode==2 and b'error:' in p.stderr and b'Traceback' not in p.stderr,p.stderr
        return
    assert p.returncode==0,p.stderr
    return json.loads(p.stdout)


def check(project,preview,work):
    shot=project/'rodaje'
    job=json.loads((project/'job.json').read_bytes())
    plan=job['request']['plan']
    line=plan['line'].removesuffix(' vivo')+' gesto'
    expected=dict(line=line,frames=plan['frames'],unet=0)
    review=cli('actua',project,'-r')
    assert review==cli('actua',shot/'noche','-r') and review['unet']==0
    assert type(review['check_mouth']) is bool
    if review['check_mouth']:
        expected['check_mouth']=True
    assert cli('actua',project)==cli('actua',shot)==expected
    dest=work/'denied'
    for args in ((dest,'-r'),('-s',), (work,), (dest,'-f',''), (dest,'-f','0,0'),
                 (dest,'-f',str(plan['frames'])),(dest,'-f',','.join(map(str,range(17))))):
        cli('actua',project,*args,fail=True)
        assert not dest.exists()
    fake=work/'project'
    (fake/'rodaje').mkdir(parents=True)
    shutil.copyfile(shot/'request.json',fake/'rodaje/request.json')
    job['request']['seed']+=1
    (fake/'job.json').write_text(json.dumps(job))
    cli('actua',fake,dest,fail=True)
    doc=json.loads((preview/'result.json').read_bytes())
    ticks=[row['tick'] for row in doc['frames']]
    assert doc['preview'] and doc['plan']['line']==line and len(ticks)>1
    picks=','.join(map(str,ticks))
    path=work/'stills'
    shutil.copytree(preview,path)
    for options in (('--foto',picks),('--boceto',),('--boceto','--foto',str(ticks[0])),
                    ('--boceto','--foto',picks,'-c',work/'cache')):
        cli('plano',shot/'noche',path,*options,'-o',dest,fail=True)
        assert not dest.exists() and not (work/'cache').exists()
    photo=path/f'frame_{ticks[-1]:03d}.png'
    photo.write_bytes((path/f'frame_{ticks[0]:03d}.png').read_bytes())
    cli('plano',shot/'noche',path,'--boceto','--foto',picks,'-o',dest,fail=True)
    assert not dest.exists()
    return dict(plan=expected,refused=13)


def benchmark(line):
    # Same completed Cine project, same signal and two outputs. Count neither
    # mkdir nor responses. The caller compares all actual outputs separately.
    import shlex
    import tiktoken
    commands=[['./dirige','p/rodaje/noche',line,'--cine','-o','g/toma'],
              ['./plano','p/rodaje/noche','g/toma','-fts','-o','g/ancho'],
              ['./actua','p','g','-s']]
    text=[shlex.join(c) for c in commands]
    enc=tiktoken.get_encoding('o200k_base')
    costs=[len(enc.encode_ordinary(s)) for s in text]
    assert sum(costs[:2])>costs[2]
    return dict(commands=text,tokenizer=enc.name,version=tiktoken.__version__,
                counts=costs,regular=sum(costs[:2]),compact=costs[2])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('preview',type=Path)
    parser.add_argument('--tokens',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    with tempfile.TemporaryDirectory() as temp:
        result=check(args.project,args.preview,Path(temp))
    if args.tokens:
        result['inputs']=benchmark(result['plan']['line'])
    print(json.dumps(result,separators=(',',':')))
