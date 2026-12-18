"""Keep the same intent and shortlist a less disruptive finger radius.
Use only local render folders and observations from a trusted observer.
"""
import argparse
import json
from pathlib import Path
import tempfile

from digit import skeleton
from digit_review import measure
from motion_review import evaluate
from worker import require


def select(nex,control,folders):
    require(2<=len(folders)<=4,'compare two to four recorded shots')
    reference = None
    items = []
    ranks = []
    radii = set()
    with tempfile.TemporaryDirectory() as tmp:
        for i,folder in enumerate(folders,1):
            data = json.loads((folder/'receipt.json').read_bytes())
            d = data['job']['digit']
            intent = {k:v for k,v in d.items() if k!='radius'}
            key = [intent,data['backend'],data['nex_sha256'],data['source_sha256'],
                   data['frames'][0],data['tokenization']]
            if reference is None:
                reference = key
            require(key==reference and d['radius'] not in radii,'compare radii only')
            radii.add(d['radius'])
            obs = [json.loads(line) for line in (folder/'observations.jsonl').read_bytes().splitlines()]
            wrist = evaluate(folder,'wave',lambda _:obs)
            proofs = [skeleton(nex,Path(tmp),d,t)[1] for t in data['track']]
            require(proofs==data['digit_track'],'projection changed')
            details = measure(folder,control)
            flags = sorted(set(wrist['flags']+details['flags']))
            width,tip = (max(row[k] for row in details['frames'])
                         for k in ('adjacent_width_delta_px','tip_error_px'))
            items.append(dict(take=i,radius=d['radius'],width_delta_px=width,
                              max_tip_error_px=tip,flags=flags))
            if not flags:
                ranks.append((width,tip,i))
    return dict(review_take=min(ranks)[2] if ranks else None,takes=items)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nex',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('folders',nargs='+',type=Path)
    a = p.parse_args()
    print(json.dumps(select(a.nex.resolve(),a.control,a.folders),indent=2))
