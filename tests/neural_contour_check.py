"""Replay generated-image diagnostics without Vision, a GPU or weights."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from features import drift, resolve
from pose import assess, open_hand, silhouette
from review import review
from worker import parse_job
from render import digest
from texture import finish


def refused(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('accepted invalid input')


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    study = HERE/'contour-study'
    records = json.loads((study/'scores.json').read_text())
    frames = [json.loads(line) for line in (study/'hands.jsonl').read_text().splitlines()]
    assert len(records)==len(frames)==4
    for i,(frame,record) in enumerate(zip(frames,records),1):
        path = study/f'hand-{i}/image.png'
        assert digest(path)==record['sha256']
        stats = assess(frame,path,512,512)
        assert stats['flags']==record['stats']['flags']
        assert stats['sections']==record['stats']['sections']
    # Vision previously passed this seven-digit hand with 21 confident joints.
    assert not open_hand(frames[0],512,512)['flags']
    assert records[0]['stats']['flags']==['unexpected-finger-direction']
    assert records[3]['stats']['aligned']==3 and not records[3]['stats']['flags']
    # A synthetic extra stripe between predicted digits must invalidate the pose.
    def point(name):
        return np.array([80+32*'IMRP'.index(name[0]),160 if name.endswith('MCP') else 40])
    img = np.zeros((256,256,3),dtype='uint8')
    for col in range(80,177,32):
        img[:,col-7:col+7] = 160
    assert not silhouette(point,img)['flags']
    img[:,91:101] = 160
    assert silhouette(point,img)['flags']==['uncertain-silhouette']
    assert silhouette(point,img[::-1,::-1])['flags']
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        for name in ('portrait','cpu'):
            folder = study/name
            receipt = json.loads((folder/'receipt.json').read_text())
            job = receipt['job']
            w,h = job['width'],job['height']
            frame = receipt['features']['frame']
            assert drift(frame,frame,w,h)==0
            assert resolve(frame,w,h)==receipt['features']['boxes']
            refused(parse_job,dict(job,regions=[]))
            refused(parse_job,dict(job,protect='any'))
            for faces in ([],[{}],frame['faces']*2):
                refused(resolve,{'faces':faces},w,h)
            for point_value in ([0,0],[-1,2],[float('nan'),.3],[True,.4],[.1,.2,.3]):
                broken=deepcopy(frame)
                broken['faces'][0]['nose']=[point_value]*4
                refused(resolve,broken,w,h)
            dest = tmp/name
            result = finish(Path(sys.argv[1]),folder,dest)
            archived = json.loads((study/(name+'-safe')/'texture.json').read_text())
            assert len(result['variants'])==len(job['regions'])
            for row,prior in zip(result['variants'],archived['variants']):
                assert row.get('skipped')==prior.get('skipped')
                if not row.get('skipped'):
                    assert row['sha256']==prior['sha256'] and row['peak']<=10
            shutil.copytree(folder,tmp/(name+'-tamper'))
            altered = tmp/(name+'-tamper')/'region-1.png'
            with Image.open(altered) as image:
                changed = np.array(image.convert('RGB'))
            x,y,_,_ = receipt['features']['boxes'][0]
            changed[y,x,0] ^= 1
            Image.fromarray(changed).save(altered)
            receipt['outputs'][1]['sha256']=digest(altered)
            (altered.parent/'receipt.json').write_text(json.dumps(receipt))
            try:
                review(altered.parent)
            except ValueError as error:
                assert 'protected pixels' in str(error)
            else:
                raise AssertionError('changed protected pixel accepted')
            receipt['features']['boxes']=[]
            (tmp/(name+'-tamper')/'receipt.json').write_text(json.dumps(receipt))
            refused(review,tmp/(name+'-tamper'))
    print('PASS pose replay, extra stripe, facial locks, malformed observations, texture replay')


if __name__=='__main__':
    main()
