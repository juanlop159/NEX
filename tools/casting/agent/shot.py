"""Compact bilingual directions. Render flags and cache checks belong to take.py."""
import argparse
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unicodedata

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from take import HERE, arguments, execute
from production import PLACES
from portrait_cast import manifest
from render import vector
from worker import require

DEFAULT = [[k,s,t,3 if k=='nai' else 2,4] for k,s,t in manifest(HERE/'sample.json')]
DEFAULT.append(['eli',2654,'adult man with short dark brown hair, short beard, charcoal wool coat',3,2])
LOCATIONS = [None, PLACES['nai'], PLACES['luz'], 'night, old hotel lobby, copper lamps, shallow focus',
             'harbour at night, blue fishing boats, rain, lighthouse']


def expand(nex, line, cast=DEFAULT):
    require(line.isprintable() and 3<=len(line)<=160, 'one short shot')
    text,sep,custom = line.partition('|')
    words = unicodedata.normalize('NFC',text).strip().lower().replace('í','i')
    require(words.isascii() and '|' not in custom, 'one location')
    require(isinstance(cast,list) and 1<=len(cast)<=64, 'cast rows')
    for row in cast:
        require(isinstance(row,list) and len(row)==5 and type(row[0]) is str
                and row[0].isascii() and row[0].isalnum() and row[0].islower()
                and type(row[1]) is int and type(row[2]) is str and len(row[2])<=98
                and row[2] not in PLACES and type(row[3]) is int and type(row[4]) is int,
                'cast row is name, seed, description, blink, attempts')
    with tempfile.TemporaryDirectory() as d:
        (Path(d)/'shot.txt').write_text(words)
        (Path(d)/'cast.json').write_text(json.dumps(cast))
        proc = subprocess.run([str(nex.resolve()),'run',str(HERE/'agent/shot.nex')],cwd=d,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
        require(proc.returncode==0,'unknown actor, place or conflicting cues: '+proc.stderr.decode()[:160])
        idx,loc,voice,rain,side,turn = vector(proc.stdout.strip(),6)
    _,seed,subject,blink,attempts = cast[int(idx)]
    require((bool(sep) and bool(custom.strip()))==(loc==0) and (not sep or loc==0),
            'use set | English location')
    args = [subject,'--place',LOCATIONS[int(loc)] or custom.strip(),'--seed',str(seed),
            '--blink',str(blink),'--attempts',str(attempts)]
    if voice!=5:
        args.extend(['--voice',str(int(voice))])
    if rain:
        args.append('--rain')
    if side!=1:
        args.extend(['--side',str(int(side))])
    if turn!=2.5:
        args.extend(['--turn',str(turn)])
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('line')
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--cast',type=Path)
    p.add_argument('--show',action='store_true')
    a,rest = p.parse_known_args()
    require(all(x.split('=')[0] in {'--weights','--backend','--assets','--out','--render',
            '--replay','--preview','--mp4'} for x in rest if x.startswith('--')), 'unknown execution flag')
    full = expand(a.nex,a.line,manifest(a.cast) if a.cast else DEFAULT)
    opts = arguments(full+['--nex',str(a.nex),*rest])
    if a.show:
        print(json.dumps(full))
    else:
        execute(opts)


if __name__=='__main__':
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc))
