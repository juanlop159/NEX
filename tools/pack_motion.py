"""Lossless short requests for a trusted local motion preset. Never starts a render."""
import argparse
import json
import os
from pathlib import Path
import sys

from brief import NEURAL, encode, expand, series, unique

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


def pack_series(name,jobs):
    """Share scene edits once and transmit correlated parameters in order."""
    if not 2<=len(jobs)<=4:
        raise ValueError('expected two to four motions')
    for job in jobs:
        parse_motion(job)
    columns = {}
    for job in jobs[1:]:
        for field,_ in changed(jobs[0],job):
            columns[field] = []
    if not 1<=len(columns)<=8:
        raise ValueError('expected one to eight varying parameters')
    request = {'motion':name}
    template = expand(request)
    # Enumerating leaves recovers a default even when only the first job
    # overrides it. changed() rejects incompatible shapes and non-scalars.
    common = {k:v for k,v in changed(template,jobs[0]) if k not in columns}
    for field,values in columns.items():
        for job in jobs:
            item = job
            for part in field.split('.'):
                item = item[int(part) if part.isdigit() else part]
            values.append(item)
    candidates = []
    shared = dict(request,set=common) if common else request
    alternatives = [shared]
    try:
        alternatives.append(pack(name,expand(shared)))
    except ValueError:
        pass  # A temporary prompt without the varied endpoint can be invalid.
    sparse = [{k:v for k,v in changed(template,j) if k in columns} for j in jobs]
    for base in alternatives:
        for key,values in [('vary' if len(columns)==1 else 'takes',columns),('takes',sparse)]:
            packed = {**base,key:values}
            try:
                if len(encode(packed).encode())<=8192 and encode(series(packed))==encode(jobs):
                    candidates.append(packed)
            except ValueError:
                continue
    if not candidates:
        raise ValueError('cannot express these jobs exactly in one request')
    return min(candidates,key=lambda v:len(encode(v).encode()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset',required=True)
    p.add_argument('--job',required=True,type=Path,action='append',help='repeat for 2–4 paired takes')
    a = p.parse_args()
    if not __debug__ or len(a.job)>4 or any(f.stat().st_size>8192 for f in a.job):
        p.error('enable assertions and supply up to four jobs of at most 8192 bytes each')
    jobs = [json.loads(f.read_bytes(),object_pairs_hook=unique) for f in a.job]
    print(encode(pack(a.preset,jobs[0]) if len(jobs)==1 else pack_series(a.preset,jobs)))
