"""Measure shell input for the same job, independent of response or inference cost."""
from pathlib import Path
import argparse
import json
import shlex
import subprocess

import tiktoken

ROOT=Path(__file__).resolve().parents[1]


def count(nex,cast,line,place):
    codec=tiktoken.get_encoding('o200k_base')
    parts=[['./retrato',cast,'--seed','5957','--metal','20','-o','foto'],
           ['./nocturno','foto','--place',place,'--metal','38','--preparar','-o','noche'],
           ['./dirige','noche',line,'--reflejos','--parpado','--volumen','--cache','cache','-o','toma']]
    brief=['./rueda',cast,line,'--seed','5957','--place',place,'--volumen']
    plan=json.loads(subprocess.check_output([*brief,'--nex',nex],cwd=ROOT,timeout=40))
    expanded=json.loads(subprocess.check_output(['./dirige',line,'--nex',nex],cwd=ROOT,timeout=40))
    portrait=json.loads(subprocess.check_output(['./retrato',cast,'--seed','5957','--nex',nex],
                                               cwd=ROOT,timeout=40))
    assert plan['plan']==expanded and portrait['seed']==plan['seed']==5957
    assert plan['place']==place and plan['subject'] in portrait['prompt'] and plan['volume']
    assert plan['unet']==58 and plan['side']==1 and not plan['rain']
    commands=[' && '.join(map(shlex.join,parts)),shlex.join([*brief,'--metal','58','-o','rodaje'])]
    a,b=[len(codec.encode_ordinary(text)) for text in commands]
    assert b<a
    return dict(cast=cast,commands=commands,tokens=[a,b],saved_percent=round(100*(a-b)/a,1))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('nex',type=Path)
    exe=ap.parse_args().nex.resolve()
    examples=[('Nai','izq19 duda der18 sonrie frente calma piano',
               'cinema at night, blurred warm marquee lights'),
              ('Luz','der17 alerta izq15 duda frente sonrie cuerdas',
               'small jazz club stage, grand piano, amber lamps, midnight')]
    print(json.dumps(dict(codec='o200k_base',tiktoken=tiktoken.__version__,
                          examples=[count(exe,*args) for args in examples]),separators=(',',':')))
