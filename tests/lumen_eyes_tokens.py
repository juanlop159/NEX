"""Measure terminal text for the same strict regression question in two modes."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess

import tiktoken


def measure(exe,skin=False,cornea=False,emitter=False,wet=False,sight=False):
    codec=tiktoken.get_encoding('o200k_base')
    messages={}
    program='tests/lumen_relief_review.py' if skin else 'tests/lumen_eyes_review.py'
    for mode,flags in [('detail',['--details']),('alerts',[])]:
        data=['--sight'] if sight else ['--wet'] if wet else ['--emitter'] if emitter else ['--cornea'] if cornea else []
        cmd=['python3',program,str(exe),'--gate',*data,*flags]
        proc=subprocess.run(cmd,text=True,capture_output=True,timeout=300)
        assert proc.returncode in (0,3),proc.stderr
        fields=[shlex.join(cmd),proc.stdout.rstrip('\n'),proc.stderr.rstrip('\n')]
        assert not fields[-1],fields[-1]
        counts=[len(codec.encode_ordinary(s)) for s in fields]
        messages[mode]=dict(command=fields[0],reply=json.loads(fields[1]),
                            exit=proc.returncode,counts=counts,tokens=sum(counts))
    # Reconstruct the same exceptions independently from the detailed report.
    detail=messages['detail']['reply']
    exceptions={}
    total=0
    for name,media in detail.items():
        for medium,groups in media.items():
            for key,info in groups.items():
                total+=1
                higher=key=='correlation'
                if (info['after']<info['before'] if higher else info['after']>info['before']):
                    out=exceptions.setdefault(name+'.'+medium,{})
                    out[key]=float(format(info['after']-info['before'],'.4g'))
    assert total==(72 if skin else 48)
    assert messages['alerts']['reply']==dict(checked=total,worse=exceptions)
    assert messages['detail']['exit']==messages['alerts']['exit']==(3 if exceptions else 0)
    assert messages['alerts']['tokens']<messages['detail']['tokens']
    return dict(encoding='o200k_base',messages=messages)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--skin',action='store_true',help='also include registered cheek scores')
    mode.add_argument('--cornea',action='store_true',help='use the paired cornea recordings')
    mode.add_argument('--emitter',action='store_true',help='use the finite light recordings')
    mode.add_argument('--wet',action='store_true',help='use the wet surface recordings')
    mode.add_argument('--sight',action='store_true',help='use the directed gaze recordings')
    args=p.parse_args()
    print(json.dumps(measure(args.nex,args.skin,args.cornea,args.emitter,args.wet,args.sight),separators=(',',':'),allow_nan=False))
