"""Small assistant requests for bundled, revision-specific NEX jobs."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NEURAL = ROOT/'tools/neural'


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('duplicate keys')
    return dict(pairs)


def expand(request):
    if type(request) is not dict or set(request)-{'image','video','set'}:
        raise ValueError('expected a single template and optional set')
    if ('image' in request) == ('video' in request):
        raise ValueError('select one medium')
    if 'image' in request:
        name = request['image']
        if type(name) is not str or not re.fullmatch('[a-z0-9-]{1,48}',name):
            raise ValueError('invalid image preset')
        path = NEURAL/'jobs'/(name+'.json')
    else:
        if request['video'] != 'edit':
            raise ValueError('unknown timeline')
        path = ROOT/'examples/creator/edit.json'
    if not path.is_file() or path.is_symlink():
        raise ValueError('unknown template')
    target = json.loads(path.read_text())
    edits = request.get('set',{})
    if not isinstance(edits,dict) or len(edits)>32:
        raise ValueError('expected at most 32 edits')
    for field,replacement in edits.items():
        keys = field.split('.')
        if not 1<=len(keys)<=8 or not all(re.fullmatch('[A-Za-z_][A-Za-z_0-9]*|0|[1-9][0-9]{0,3}',k) for k in keys):
            raise ValueError('bad path')
        parent = target
        for index,k in enumerate(keys):
            if type(parent) is list and k.isdigit() and int(k)<len(parent):
                key = int(k)
            elif type(parent) is dict and k in parent:
                key = k
            else:
                raise ValueError('no such field')
            old = parent[key]
            if index+1 == len(keys):
                if k in ('kind','file','src','path') or type(old) not in (str,float,int):
                    raise ValueError('only existing media parameters can be edited')
                if type(old) != type(replacement) and not (type(old) is float and type(replacement) is int):
                    raise ValueError('wrong type')
                if type(replacement) is str and len(replacement)>256:
                    raise ValueError('oversize text')
                parent[key] = replacement
            parent = old
    if len(encode(target).encode()) > 8192:
        raise ValueError('oversize job')
    return target


def series(request):
    """Expand one sweep without a Cartesian product or silent overrides."""
    if type(request) is not dict or 'vary' not in request:
        return [expand(request)]
    varying = request['vary']
    if type(varying) is not dict or len(varying)!=1 or type(request.get('set',{})) is not dict:
        raise ValueError('vary one existing scalar field')
    field,values = next(iter(varying.items()))
    if field in request.get('set',{}) or type(values) is not list or not 2<=len(values)<=4:
        raise ValueError('vary takes two to four values, separate from set')
    base = {k:v for k,v in request.items() if k!='vary'}
    jobs = [expand({**base,'set':{**base.get('set',{}),field:v}}) for v in values]
    if any(job in jobs[:i] for i,job in enumerate(jobs)):
        raise ValueError('duplicate jobs')
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--request',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--nex',type=Path)
    p.add_argument('--backend',choices=['cpu','metal','cuda'])
    p.add_argument('--weights',type=Path)
    p.add_argument('--landmarks',type=Path)
    p.add_argument('--render',action='store_true')
    a = p.parse_args()
    if not __debug__ or a.out.exists() or a.request.stat().st_size>8192:
        p.error('enable assertions and use a fresh directory and request <=8192 bytes')
    request = json.loads(a.request.read_bytes(),object_pairs_hook=unique)
    jobs = series(request)
    still = 'image' in request
    if a.render and (not a.nex or (still and not (a.backend and a.weights))):
        p.error('render requires --nex and, for images, --backend and --weights')
    if still:
        sys.path.insert(0,str(NEURAL))
        from worker import parse_job
        for job in jobs:
            parsed = parse_job(job)
            if a.render and parsed.auto_features and not (a.landmarks and a.landmarks.is_file()):
                p.error('feature protection requires --landmarks')
    folder = a.out.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    if len(jobs)==1:
        print(encode(execute(a,folder,still,jobs[0])))
        return
    results = []
    for i,job in enumerate(jobs,1):
        item = folder/str(i)
        item.mkdir()
        results.append(dict(folder=item.name,**execute(a,item,still,job)))
        (folder/'manifest.json').write_text(encode(results)+'\n')
    print(encode({'count':len(results),'manifest':'manifest.json'}))


def execute(a,folder,still,job):
    filename = 'job.json' if still else 'edit.json'
    raw = encode(job).encode()
    (folder/filename).write_bytes(raw)
    status = {'job':filename,'sha256':hashlib.sha256(raw).hexdigest()}
    if a.render:
        exe = str(a.nex.resolve())
        env = dict(os.environ,NEX_NO_UPDATE='1')
        with (folder/'worker.log').open('wb') as log:
            def invoke(args, capture=False):
                return subprocess.run(args, env=env, cwd=folder, check=True, stderr=log,
                                      stdout=subprocess.PIPE if capture else log, timeout=1800).stdout
            if still:
                invoke([sys.executable,'-B',str(NEURAL/'worker.py'),'--job',filename,
                        '--weights',str(a.weights.resolve()),'--nex',exe,'--backend',a.backend,'--out','render']+
                       (['--landmarks',str(a.landmarks.resolve())] if a.landmarks else []))
                status['result'] = 'render/receipt.json'
            else:
                cmd = [exe,'run',str(ROOT/'tools/creator_render.nex')]
                meta = json.loads(invoke(cmd+['-1','0'],True))
                if meta['frames'] > 240 or job['w']*job['h']>1920*1080:
                    raise ValueError('brief render budget exceeded')
                invoke(cmd+['0','0'])
                invoke([exe,'movie','.',str(job['fps']),str(meta['frames']),'film.avi'])
                status['result'] = 'film.avi'
    return status


if __name__=='__main__':
    main()
