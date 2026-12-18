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
    if type(request) is not dict or len(set(request)&{'image','video','motion'})!=1:
        raise ValueError('select one medium')
    motion = 'motion' in request
    allowed = {'image','video','set','motion'}
    if motion:
        allowed.update(('scene','poses','views','turn'))
    if set(request)-allowed:
        raise ValueError('unexpected brief fields')
    if 'image' in request or motion:
        name = request['motion' if motion else 'image']
        if type(name) is not str or not re.fullmatch('[a-z0-9-]{1,48}',name):
            raise ValueError('invalid image preset')
        path = NEURAL/('motions' if motion else 'jobs')/(name+'.json')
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
    if 'turn' in request:
        turn = request['turn']
        if ('views' in request or target.get('head',{}).get('single') is not True
                or type(turn) is not list or len(turn) not in (2,5)
                or any(type(x) is not int for x in turn)):
            raise ValueError('use two signed angles or pivot x, y, scale and two angles')
        pivot = turn[:3] if len(turn)==5 else target['head']['start'][:3]
        request = dict(request,views=[[*pivot,angle] for angle in turn[-2:]])
    if 'views' in request:
        views = request['views']
        if ('head' not in target or type(views) is not list or len(views)!=2 or
                any(type(v) is not list or len(v)!=4 or any(type(x) is not int for x in v)
                    for v in views) or
                any(k.startswith(('head.start.','head.finish.')) for k in edits)):
            raise ValueError('expected two head views without conflicting edits')
        # Pass through the existing scalar edit and motion validation paths.
        edits = {**edits,**{f'head.{key}.{i}':n
                 for key,v in zip(('start','finish'),views) for i,n in enumerate(v)}}
    if motion and ('scene' in request or 'poses' in request):
        scene,poses = request.get('scene'),request.get('poses')
        if (type(scene) is not str or scene.count('{}')!=1 or
                type(poses) is not list or len(poses)!=2 or
                any(type(s) is not str or not s.strip() for s in poses) or
                set(edits)&{'prompt','end'}):
            raise ValueError('use one {} in scene and two pose descriptions')
        target['prompt'],target['end'] = [scene.replace('{}',pose) for pose in poses]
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
    if type(request) is not dict or not {'vary','takes'} & set(request):
        return [expand(request)]
    paired = 'takes' in request
    key = 'takes' if paired else 'vary'
    columns = request[key]
    fixed = request.get('set',{})
    if type(fixed) is not dict or (paired and ('motion' not in request or 'vary' in request)):
        raise ValueError('takes requires motion and is separate from vary')
    if paired and type(columns) is list:
        # Each sparse row starts from the common preset, never from its predecessor.
        if not 2<=len(columns)<=4 or any(type(v) is not dict for v in columns):
            raise ValueError('expected two to four edit maps')
        rows = columns
    else:
        if type(columns) is not dict or not (2<=len(columns)<=8 if paired else len(columns)==1):
            raise ValueError('vary one field or pair two to eight motion parameters in takes')
        if any(type(v) is not list or not 2<=len(v)<=4 for v in columns.values()):
            raise ValueError('use two to four values per field')
        if len({len(v) for v in columns.values()})!=1:
            raise ValueError('unpaired takes')
        rows = [dict(zip(columns,row)) for row in zip(*columns.values())]
    fields = set().union(*rows)
    if not 1<=len(fields)<=8 or fields & set(fixed):
        raise ValueError('use one to eight fields separate from set')
    base = {k:v for k,v in request.items() if k!=key}
    jobs = [expand({**base,'set':{**fixed,**row}}) for row in rows]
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
    p.add_argument('--mosaic',type=int,metavar='RESTART',help='refine a still at twice the width and height')
    p.add_argument('--inbetween',action='store_true',help='interpolate a second, double-rate neural shot')
    p.add_argument('--share-decode',action='store_true',
                   help='run diffusion once for compatible portrait decoder variants')
    a = p.parse_args()
    if not __debug__ or a.out.exists() or a.request.stat().st_size>8192:
        p.error('enable assertions and use a fresh directory and request <=8192 bytes')
    request = json.loads(a.request.read_bytes(),object_pairs_hook=unique)
    jobs = series(request)
    neural = 'video' not in request
    motion = 'motion' in request
    if a.render and (not a.nex or (neural and not (a.backend and a.weights))):
        p.error('render requires --nex and, for images, --backend and --weights')
    if neural:
        sys.path.insert(0,str(NEURAL))
        from worker import parse_job
        from motion import parse_motion
        for job in jobs:
            parsed = parse_motion(job) if motion else parse_job(job)
            if a.render and parsed.auto_features and not (a.landmarks and a.landmarks.is_file()):
                p.error('feature protection requires --landmarks')
    if a.mosaic is not None:
        if not a.render or motion or not neural:
            p.error('--mosaic requires a neural still and --render')
        from mosaic import validate
        for job in jobs:
            validate(job,a.mosaic)
    if a.inbetween and not (a.render and motion and not a.share_decode):
        p.error('--inbetween requires a neural motion render without --share-decode')
    if a.share_decode:
        if not motion or not a.render:
            p.error('--share-decode needs --render and paired motion jobs')
        from motion import validate_batch
        validate_batch(jobs)
    folder = a.out.resolve()
    folder.mkdir(parents=True,exist_ok=False)
    if a.share_decode:
        data = folder/'jobs.json'
        data.write_text(encode(jobs))
        with (folder/'worker.log').open('wb') as log:
            subprocess.run([sys.executable,'-B',str(NEURAL/'motion.py'),'--batch','--job',str(data),
                '--weights',str(a.weights.resolve()),'--nex',str(a.nex.resolve()),'--backend',a.backend,
                '--out',str(folder/'takes')],cwd=folder,env=dict(os.environ,NEX_NO_UPDATE='1'),
                check=True,stdout=log,stderr=log,timeout=1800)
        results = []
        for i,job in enumerate(jobs,1):
            target = folder/'takes'/str(i)
            raw = encode(job).encode()
            (target/'job.json').write_bytes(raw)
            results.append(dict(folder='takes/'+str(i),job='job.json',
                                sha256=hashlib.sha256(raw).hexdigest(),result='render/receipt.json'))
        (folder/'manifest.json').write_text(encode(results)+'\n')
        print(encode(dict(count=len(jobs),manifest='manifest.json')))
        return
    if len(jobs)==1:
        print(encode(execute(a,folder,neural,motion,jobs[0])))
        return
    results = []
    for i,job in enumerate(jobs,1):
        item = folder/str(i)
        item.mkdir()
        results.append(dict(folder=item.name,**execute(a,item,neural,motion,job)))
        (folder/'manifest.json').write_text(encode(results)+'\n')
    print(encode({'count':len(results),'manifest':'manifest.json'}))


def execute(a,folder,neural,motion,job):
    filename = 'job.json' if neural else 'edit.json'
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
            if neural:
                script = 'motion.py' if motion else 'worker.py'
                extra = []
                if a.mosaic is not None:
                    script = 'mosaic.py'
                    extra = ['--restart',str(a.mosaic)]
                invoke([sys.executable,'-B',str(NEURAL/script),'--job',filename,
                        '--weights',str(a.weights.resolve()),'--nex',exe,'--backend',a.backend,'--out','render']+extra+
                       (['--landmarks',str(a.landmarks.resolve())] if a.landmarks and not motion else []))
                status['result'] = 'render/receipt.json'
                if a.mosaic is not None:
                    invoke([sys.executable,'-B',str(NEURAL/'consistency.py'),
                            '--folder','render','--out','checked'])
                    status['consistent'] = 'checked/consistent.png'
                    status['quality'] = 'checked/quality.json'
                if a.inbetween:
                    invoke([sys.executable,'-B',str(NEURAL/'inbetween.py'),'--nex',exe,
                            '--source','render','--out','double'])
                    status['double'] = 'double/receipt.json'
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
