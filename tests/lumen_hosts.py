"""Re-decode the two downloaded workflow artifacts and a local optical replay."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/lumen'))
from print_audio import verify,digest


def audit(local,arm,amd):
    results={}
    images={}
    def read(file):
        return json.loads(file.read_bytes())
    for arch,folder in [('aarch64',arm),('x86_64',amd),('local',local)]:
        if arch=='local':
            doc=read(folder/'night.json')
            frames=folder/'fixture'
            original=read(folder/'write.json')
            source=dict()
        else:
            assert arch==(folder/'arch.txt').read_text().strip()
            doc=read(folder/'optics.json')
            frames=folder/'frames'
            original=read(folder/'file.json')
            assert original==read(folder/'read.json')==read(folder/'print.json')
            source=dict(commit=(folder/'commit.txt').read_text().strip(),
                        legacy_aac_delta=read(folder/'native.json')['decoders']['native']['delta'])
        assert doc['lights']==1120 and doc['peak']<1e-10
        assert set(doc['frames'])=={'0','61','158','170','194'}
        assert {'scatter.nex','night.py','socket.nex'}<=set(doc['optics'])
        assert set(doc['stems'])=={'accent','air','resonance','music'}
        for name,sha in doc['optics'].items():
            assert Path(name).name==name and digest(ROOT/'tools/lumen'/name)==sha
        kit=frames/'kit'
        for stem,sha in doc['stems'].items():
            assert digest(kit/(stem+'.wav'))==sha
        assert verify(kit,kit/'print.mkv')==original
        images[arch]=[]
        for name,item in sorted(doc['frames'].items(),key=lambda pair:int(pair[0])):
            with Image.open(frames/f'{int(name):03d}.png') as picture:
                pixels=np.asarray(picture)
            assert pixels.shape==(396,704,3)
            assert hashlib.sha256(pixels.tobytes()).hexdigest()==item['raw']
            images[arch].append(pixels)
        results[arch]=dict(**source,print=original,stems=doc['stems'],optics=doc['optics'],
                           nex=doc['nex'],peak=doc['peak'])
    assert results['aarch64']['commit']==results['x86_64']['commit']
    differences={}
    for a,b in itertools.combinations(images,2):
        for key in ('stems','print','optics'):
            assert results[a][key]==results[b][key]
        delta=np.abs(np.int16(images[a])-np.int16(images[b]))
        differences[f'{a}/{b}']=dict(values=delta.size,different=int(np.count_nonzero(delta)),
                                     maximum=int(delta.max()),exact=int((delta.max((1,2,3))==0).sum()))
    return dict(hosts=results,differences=differences)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('local','arm','amd'):
        p.add_argument(key,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2))
