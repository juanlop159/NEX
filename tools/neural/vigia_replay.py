"""A trusted local bank may be replayed without loading CLIP or U-Net."""
import json
import numpy as np
from vigia_bank import ANGLES, SIZE, WEIGHTS, VERSION, LEGACY, mode, provenance
from dupla import digest, fingerprint, require


def read(folder, name, limit, signature=None):
    path = folder/name
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=limit,
            'missing, linked or oversize '+name)
    if signature:
        require(digest(path)==signature,'changed '+name)
    return path.read_bytes()


def load_bank(folder, nex, backend=None):
    require(folder.is_dir() and not folder.is_symlink(),'unexpected bank path')
    meta = json.loads(read(folder,'bank.json',262144))
    engine = meta['backend']
    require(engine in ('cpu','cuda','metal') and (backend is None or backend==engine),
            'incompatible engine')
    require(meta['version'] in (LEGACY,VERSION) and meta['nex']==digest(nex) and
            meta['weights']==WEIGHTS and meta['sources']==provenance(engine,meta['version']) and
            mode(engine)==meta['mode'],'incompatible bank, sources or runtime')
    require(meta['unet']==(54 if meta['reused'] else 70) and
            len(meta['scene']['trace'])==20 and len(meta['scene']['moon'])==3 and
            len(meta['lids']['steps'])==18 and len(meta['poses'])==len(ANGLES),'bad cost or traces')
    stamps = meta['files']
    pictures = {'scene.png','rest.png','component.png','estimate.png'}
    if meta['version']==LEGACY:
        require('camera' not in meta,'unversioned camera record')
    else:
        from penumbra_zoom import validate
        if validate(meta,folder,nex):
            pictures.add('wide.png')
        zoomed=bool(meta['camera']['zoom'])
        for step,item in enumerate(meta['scene']['trace'],1):
            t=max(0.,min(1.,(17-step)/3))
            blend=float(step<=7) if zoomed else t*t*(3-2*t)
            context=2 if step<=(7 if zoomed else 16) else 1
            require(isinstance(item,dict) and item.get('step')==step and
                    item.get('context')==context and item.get('projection')==blend and
                    all(isinstance(item.get(key),str) and len(item[key])==64 and
                        all(x in '0123456789abcdef' for x in item[key]) for key in ('raw','state')) and
                    (blend!=0 or item['raw']==item['state']),'inconsistent scene schedule')
    require(set(stamps)==pictures|{'fit.json','poses.f32'} and
            all(isinstance(v,str) and len(v)==64 for v in stamps.values()),'invalid file inventory')
    for name in pictures:
        read(folder,name,2**20,stamps[name])
    fit = json.loads(read(folder,'fit.json',65536,stamps['fit.json']))
    rig = fit['rig']
    l,r = rig['eyes']
    require(fit['subject']==stamps['estimate.png'] and rig['job']==meta['specs'][0]==meta['actor']['job']
            and meta['eye']==[(l[0]+r[0])/2,(l[1]+r[1])/2,r[0]-l[0]],'actor registration mismatch')
    data = read(folder,'poses.f32',4*np.prod(SIZE),stamps['poses.f32'])
    require(len(data)==4*np.prod(SIZE),'truncated bank')
    keys = np.frombuffer(data,dtype='<f4').reshape(SIZE)
    require(np.isfinite(keys).all(),'nonfinite bank')
    for i,deg in enumerate(ANGLES):
        them = meta['poses'][i]
        require(them['degrees']==deg and them['projection']['yaw']==deg and
                len(them['states'])==(4 if deg else 0) and
                them['sha256']==fingerprint(keys[i]),'pose mismatch')
    require(meta['lids']['sha256']==fingerprint(keys[-1]) and
            len({fingerprint(z) for z in keys})==len(keys),'counterpose mismatch')
    return meta, rig, keys
