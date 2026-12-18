"""Derive a bounded luminance variant from an already verified NEX job."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from render import digest, HERE
from review import inspect, read_image, review


def finish(nex, folder, destination):
    start = time.monotonic()
    reviews = review(folder)
    receipt = json.loads((folder/'receipt.json').read_bytes())
    outputs = receipt['outputs']
    base = read_image(folder,outputs[0],'image.png')
    h,w,_ = base.shape
    source = HERE/'texture.nex'
    report = dict(source_sha256=digest(source),nex_sha256=digest(nex),
                  receipt_sha256=digest(folder/'receipt.json'),variants=[])
    destination.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        base.tofile(tmp/'base.rgb')
        for i,decision in enumerate(reviews,1):
            row = dict(parent=outputs[i]['file'],parent_flags=decision['flags'])
            report['variants'].append(row)
            # A moved edge would imprint a ghost on the original. Apply a
            # stricter experimental floor to this derivative only.
            if decision['flags'] or decision['core_ssim'] < .80:
                row['skipped'] = 'parent-rejected' if decision['flags'] else 'texture-misalignment'
                continue
            candidate = read_image(folder,outputs[i],f'region-{i}.png')
            candidate.tofile(tmp/'alt.rgb')
            subprocess.run([str(nex.resolve()),'run',str(source),str(w),str(h)],cwd=d,
                           env=dict(os.environ,NEX_NO_UPDATE='1'),check=True,timeout=120)
            target = destination/f'texture-{i}.png'
            target.write_bytes((tmp/'texture.png').read_bytes())
            row.update(file=target.name,sha256=digest(target))
            pixels = read_image(destination,row,target.name)
            delta = pixels.astype(int)-base
            peak = int(np.abs(delta).max())
            if (peak>10 or np.any(delta!=delta[:,:,:1]) or
                    np.any(delta[np.all(base==candidate,axis=2)])):
                raise ValueError('texture invariant violated')
            row.update(peak=peak,review=inspect(base,pixels,receipt['job']['regions'][i-1]['box']))
    report['elapsed_s'] = time.monotonic()-start
    (destination/'texture.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('nex','folder','out'):
        p.add_argument('--'+key,required=True,type=Path)
    args = p.parse_args()
    finish(args.nex,args.folder,args.out)
