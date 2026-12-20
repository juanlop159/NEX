"""Optional tiktoken cost of equivalent commands and the same diagnostic question."""
import argparse
import json
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
import tiktoken

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    a=p.parse_args()
    lead='vera'
    codec=tiktoken.get_encoding('o200k_base')
    def size(s):
        return len(codec.encode_ordinary(s))
    costs={}
    for cmd,actor,name in [('ojos',None,'cine'),('muestra',None,lead),('muestra','eli','eli')]:
        option='--muelle --fijar'
        short=f'./{cmd} {option} 8'+(' --actor '+actor if actor else '')+' -o '+name
        tail=shlex.split(short)[2:]
        args=runpy.run_path(str(ROOT/'tools/lumen/bundled.py'))['pier'](tail,preview=cmd=='muestra')
        parts=['./'+cmd]
        for arg in args:
            if arg.startswith('--out='):
                parts.extend(['-o',arg[6:]])
            else:
                parts.append(arg.replace(str(ROOT)+'/', ''))
        explicit=shlex.join(parts)
        assert shlex.split(explicit)==parts
        assert size(short)<size(explicit)
        costs[name]=dict(full=explicit,short=short,tokens=[size(explicit),size(short)])
    args=runpy.run_path(str(ROOT/'tools/lumen/bundled.py'))['pier'](
        ['--contraplano','-o','cine'],preview=False)
    assert args[-4:]==['--mirada','p8/3/0@acento,p8/3/0@regreso:65','--respuesta','p8/-3/0@regreso:65']
    short='./ojos --muelle --contraplano -o cine'
    full=shlex.join(['./ojos',*(part.replace(str(ROOT)+'/', '') for part in args)]).replace('--out=cine','-o cine')
    costs['reverse']=dict(full=full,short=short,tokens=[size(full),size(short)])
    compact='./ojos set --fijar 8 -o cine'
    expanded='./ojos set --pestanas --mirada p8@acento,p8@regreso:65 --respuesta p8@regreso:65 -o cine'
    costs['take']=dict(full=expanded,short=compact,tokens=[size(expanded),size(compact)])
    counts=[]
    for flags in (['--details'],[]):
        cmd=['python3','tests/lumen_point_review.py','bin/nex',*flags,'--gate']
        job=subprocess.run([sys.executable,ROOT/cmd[1],a.nex.resolve(),*cmd[3:]],
                           stdout=subprocess.PIPE,check=False,text=True,timeout=120)
        assert job.returncode==3
        data=json.loads(job.stdout)
        if flags:
            expected=[]
            for medium in ('png','mp4'):
                for actor,areas in data[medium]['people'].items():
                    for region,d in areas.items():
                        delta=d['after'][-1]-d['before'][-1]
                        if delta>0:
                            expected.append([medium,actor,region,round(delta,6),d['worst']])
        else:
            assert data==dict(groups=8,worse=expected)
        counts.append(size(shlex.join(cmd))+size(job.stdout))
    assert counts[1]<counts[0]
    print(json.dumps(dict(codec=codec.name,version=tiktoken.__version__,commands=costs,report=counts),
                     indent=2))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main()
