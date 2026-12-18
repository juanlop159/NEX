"""Remeasure the fixed generated portraits. Requires a trusted Vision observer."""
from pathlib import Path
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from features import drift
from pose import observe
from render import digest
from review import review


def image(path):
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def compare(observer,name,before,manual):
    folder = ROOT/name
    sources = [ROOT.parent/'study'/before,ROOT.parent/'loop-study'/manual,folder]
    for source in sources:
        review(source)
    if len({digest(source/'image.png') for source in sources})!=1:
        raise ValueError('different base')
    job = json.loads((folder/'receipt.json').read_text())
    paths = [folder/'image.png']
    base = image(paths[0])
    h,w = base.shape[:2]
    mask = np.zeros((h,w),bool)
    for x,y,dx,dy in job['features']['boxes']:
        mask[y:y+dy,x:x+dx] = True
    for i in range(1,len(job['outputs'])):
        paths.extend(source/f'region-{i}.png' for source in sources)
        extra = ROOT/(name+'-safe')/f'texture-{i}.png'
        if extra.is_file():
            paths.append(extra)
    frames = observe(observer,paths)
    rows = []
    for frame,path in zip(frames[1:],paths[1:]):
        changes = (base!=image(path)).any(axis=-1)
        inside = int(changes[mask].sum())
        rows.append(dict(case=path.parent.name,file=path.name,protected=int(mask.sum()),
                         inside=inside,outside=int(changes.sum())-inside,
                         drift=round(drift(frames[0],frame,w,h),6)))
    return rows


if __name__=='__main__':
    binary = Path(sys.argv[1])
    print(json.dumps(compare(binary,'portrait','portrait-v2-metal','portrait-lock-metal')+
                     compare(binary,'cpu','cpu-detail-cpu','cpu-lock-cpu'),indent=2))
