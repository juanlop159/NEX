"""Double the sampling rate of one verified NEX shot. No weights or GPU required."""
import argparse
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, __version__ as pillow
from flow import candidates, fuse
from motion import encode_movie, parse_motion
from render import HERE, WEIGHTS, digest, vector
from review import read_image
from worker import require


def confidence(nex,tmp,features):
    n,m,channels = features.shape
    require(channels==10 and 1<=n*m<=6144 and np.all((features>=0)&(features<=12)),
            'invalid fusion evidence')
    features.astype('<f4').tofile(tmp/'features.f32')
    shutil.copyfile(HERE/'fusion.json',tmp/'fusion.json')
    data = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'fusion.nex'),str(n*m)],
                                    cwd=tmp,timeout=90,env=dict(os.environ,NEX_NO_UPDATE='1'))
    weights = vector(data.strip(),n*m*3).reshape(n,m,3)
    require(weights.min()>=0 and np.max(abs(weights.sum(axis=-1)-1))<1e-10,'invalid mixture')
    return weights.astype('f')


def mid(nex,tmp,left,right):
    evidence,means = candidates(left,right)
    weights = confidence(nex,tmp,evidence)
    return np.rint(fuse(means,weights)).clip(0,255).astype('uint8'),weights,means


def read(folder):
    path = folder/'receipt.json'
    require(path.stat().st_size<=256*1024,'oversized receipt')
    d = json.loads(path.read_bytes())
    require(d.get('version')=='nex-motion/1' and d.get('weights')==WEIGHTS,'expected a NEX neural shot')
    job = d['job']
    parse_motion(job)
    require(len(d['frames'])==job['frames'] and 48000%(2*job['fps'])==0,'bad frame count or fps')
    frames = []
    for i,rec in enumerate(d['frames']):
        name = f'frame_{i:03d}.png'
        file = folder/name
        require(not file.is_symlink() and file.stat().st_size<=2**21,'invalid PNG path or size')
        rgb = read_image(folder,rec,name)
        require(rgb.shape==(job['height'],job['width'],3),'bad frame dimensions')
        frames.append(rgb)
    return d,frames


def run(nex,source,out):
    begin = time.monotonic()
    files = ['inbetween.py','flow.py','fusion.json','fusion.nex','motion.py','render.py','review.py','worker.py']
    def sources():
        return {name:digest(HERE/name) for name in files}
    before = sources()
    receipt = digest(source/'receipt.json')
    binary = digest(nex)
    doc,frames = read(source)
    fps = doc['job']['fps']*2
    out.mkdir(parents=True,exist_ok=False)
    records = []
    with tempfile.TemporaryDirectory(prefix='nex-fusion-') as td:
        for i in range(2*len(frames)-1):
            t = time.monotonic()
            k = i//2
            dst = out/f'frame_{i:03d}.png'
            if i%2:
                rgb,w,_ = mid(nex,Path(td),frames[k],frames[k+1])
                Image.fromarray(rgb).save(dst)
                item = dict(pair=[k,k+1],mean_weights=w.mean(axis=(0,1),dtype='d').tolist())
            else:
                shutil.copyfile(source/f'frame_{k:03d}.png',dst)
                require(digest(dst)==doc['frames'][k]['sha256'],'original frame changed')
                item = dict(original=k)
            records.append(dict(file=dst.name,sha256=digest(dst),seconds=time.monotonic()-t,**item))
    encode_movie(nex,out,fps,len(records))
    require(before==sources() and binary==digest(nex) and receipt==digest(source/'receipt.json'),
            'run inputs changed')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(version='nex-inbetween/1',fps=fps,frames=records,source_sha256=before,
                  original_receipt_sha256=receipt,nex_sha256=binary,movie_sha256=digest(out/'motion.avi'),
                  os=platform.system(),arch=platform.machine(),python=platform.python_version(),
                  numpy=np.__version__,pillow=pillow,audio='silent PCM',unet_calls=0,
                  process_rss_bytes=rss if sys.platform=='darwin' else rss*1024,
                  elapsed_s=time.monotonic()-begin)
    (out/'receipt.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(f"{len(records)} frames at {fps} fps in {report['elapsed_s']:.2f}s")


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','source','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args = p.parse_args()
    if not __debug__ or args.out.exists():
        p.error('enable assertions and provide a fresh output directory')
    run(args.nex,args.source,args.out)
