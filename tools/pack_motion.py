"""Lossless short requests for a trusted local motion preset. Never starts a render."""
import argparse
import json
import os
from pathlib import Path
import sys

from brief import NEURAL, encode, expand, unique

sys.path.insert(0,str(NEURAL))
from motion import parse_motion


def changed(a,b,path=''):
    if type(a) is dict and type(b) is dict and a.keys()==b.keys():
        for k in a:
            yield from changed(a[k],b[k],path+'.'+k)
    elif type(a) is list and type(b) is list and len(a)==len(b):
        for i,(x,y) in enumerate(zip(a,b)):
            yield from changed(x,y,path+'.'+str(i))
    elif encode(a)!=encode(b):
        if type(a) not in (str,int,float) or type(b) not in (str,int,float):
            raise ValueError('incompatible template structure')
        yield path[1:],b


def pack(name,job):
    """Prefer fewer UTF-8 bytes. Require the original job to round-trip exactly."""
    parse_motion(job)
    template = {'motion':name}
    source = expand(template)
    edits = dict(changed(source,job))
    cases = [(template,edits)]
    if 'head' in job and any(k.startswith(('head.start.','head.finish.')) for k in edits):
        start,finish = job['head']['start'],job['head']['finish']
        other = {k:v for k,v in edits.items() if not k.startswith(('head.start.','head.finish.'))}
        cases.append((dict(template,views=[start,finish]),other))
        if job['head'].get('single'):
            pivot = start[:3] if start[:3]!=source['head']['start'][:3] else []
            cases.append((dict(template,turn=[*pivot,start[3],finish[3]]),other))
    if 'prompt' in edits and 'end' in edits:
        a,b = job['prompt'],job['end']
        first = os.path.commonprefix([a,b])
        last = os.path.commonprefix([s[len(first):][::-1] for s in (a,b)])[::-1]
        poses = [s[len(first):len(s)-len(last)] for s in (a,b)]
        if all(s.strip() for s in poses) and '{}' not in first+last:
            for fields,values in list(cases):
                common = dict(fields,scene=first+'{}'+last,poses=poses)
                cases.append((common,{k:v for k,v in values.items() if k not in ('prompt','end')}))
    available = []
    for fields,values in cases:
        small = dict(fields,set=values) if values else fields
        try:
            restored = expand(small)
        except ValueError:
            continue
        if encode(restored)==encode(job) and len(encode(small).encode())<=8192:
            available.append(small)
    if not available:
        raise ValueError('cannot express this exact job using the named template')
    return min(available,key=lambda v:len(encode(v).encode()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset',required=True)
    p.add_argument('--job',required=True,type=Path)
    a = p.parse_args()
    if not __debug__ or a.job.stat().st_size>8192:
        p.error('use a job of at most 8192 bytes and enable assertions')
    print(encode(pack(a.preset,json.loads(a.job.read_bytes(),object_pairs_hook=unique))))
