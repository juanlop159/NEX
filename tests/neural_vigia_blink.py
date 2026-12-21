"""Regression probe for Eli (2654/8143) on the M4. Not a general identity metric."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image


def examine(folder):
    take = json.loads((folder/'take.json').read_text())
    assert take['cue']==6 and take['yaw']==6 and not take['preview'] and len(take['records'])==80
    def frame(i):
        p = folder/f'frame_{i:03}.png'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==take['records'][i]['png']
        with Image.open(p) as im:
            assert im.size==(512,512)
            return np.asarray(im.convert('L'),dtype='f8')
    gray = np.stack([frame(i) for i in range(9,16)])
    brow = gray[:,153:165,309:342].mean(axis=(1,2))
    # Average over 22 columns first. Row range measures a visible crease,
    # not merely eyelid context or a single high contrast pixel.
    folds = [float(np.ptp(gray[3,y-6:y+7,x:x+22].mean(axis=1))) for x,y in [(231,191),(310,182)]]
    return dict(brow=brow.tolist(),range=float(np.ptp(brow)),crease=folds),take


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=Path)
    parser.add_argument('final',type=Path)
    parser.add_argument('--middle',type=Path)
    a = parser.parse_args()
    before,b = examine(a.first)
    after,f = examine(a.final)
    assert b['bank']==f['bank'] and b['wav']==f['wav']
    differences = [i for i,(x,y) in enumerate(zip(b['records'],f['records'])) if x['png']!=y['png']]
    assert 12 in differences and all(8<=i<=16 for i in differences),differences
    assert before['range']>8 and after['range']<=8
    assert min(after['crease'])>0 and all(x>=y for x,y in zip(after['crease'],before['crease']))
    result = dict(first=before,final=after,changed=differences)
    if a.middle:
        mid,m = examine(a.middle)
        assert m['bank']==f['bank'] and m['wav']==f['wav']
        assert mid['range']<=8 and all(x>y for x,y in zip(after['crease'],mid['crease']))
        result['middle']=mid
    print(json.dumps(result))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
