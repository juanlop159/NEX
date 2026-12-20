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
    p.add_argument('--muelle',action='store_true')
    a=p.parse_args()
    lead='vera' if a.muelle else 'iria'
    codec=tiktoken.get_encoding('o200k_base')
    def size(s):
        return len(codec.encode_ordinary(s))
    costs={}
    for cmd,actor,name in [('ojos',None,'cine'),('muestra',None,lead),('muestra','eli','eli')]:
        option='--muelle --lateral' if a.muelle else '--demo --perfil'
        short=f'./{cmd} {option} 100'+(' --actor '+actor if actor else '')+' -o '+name
        expand=runpy.run_path(str(ROOT/cmd))['demo']
        tail=shlex.split(short)[2:]
        if a.muelle:
            args=runpy.run_path(str(ROOT/'tools/lumen/bundled.py'))['pier'](tail,preview=cmd=='muestra')
        else:
            args=expand(tail)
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
    counts=[]
    for flags in (['--details'],[]):
        cmd=['python3','tests/lumen_flag_review.py','bin/nex',*flags,'--gate']
        if a.muelle:
            cmd.append('--muelle')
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
