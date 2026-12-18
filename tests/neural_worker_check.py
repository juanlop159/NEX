"""Offline job parsing and review guards, no model or accelerator required."""
import copy
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from worker import parse_job
from review import inspect, review


def refused(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError('accepted invalid request')


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    for path in (HERE/'jobs').glob('*.json'):
        parse_job(json.loads(path.read_bytes()))
    job = json.loads((HERE/'jobs/portrait-v2.json').read_bytes())
    for field, value in [('reference','x.png'), ('mask',True), ('latent','x.f32'),
                         ('prompt',''), ('negative','a'*257), ('seed',True),
                         ('steps',51), ('width',400), ('guidance',float('nan')),
                         ('regions',job['regions']*3)]:
        refused(parse_job, {**job,field:value})
    for field,value in [('box',[400,0,224]),('box',[8,9,192]),('box',[8,8,320]),
                        ('seed',0), ('restart',2), ('restart',19), ('input','a.jpg')]:
        invalid=copy.deepcopy(job)
        invalid['regions'][0][field]=value
        refused(parse_job, invalid)
    image=np.random.default_rng(0).integers(0,256,size=(192,192,3),dtype=np.uint8)
    box=[24,32,128]
    assert inspect(image,image,box)['disposition']=='reject'
    alt=image.copy()
    alt[33:159,25:151]=127
    assert 'detail-loss' in inspect(image,alt,box)['flags']
    alt[33:159,25:151]=0
    assert 'large-layout-change' in inspect(image,alt,box)['flags']
    alt[32,24]=0
    refused(inspect,image,alt,box)
    alt=image.copy()
    alt[50:120,50:120]=255-alt[50:120,50:120]
    assert 'structure-drift' in inspect(image,alt,box)['flags']
    alt=image.copy()
    alt[50:120,50:120]=image[50:120,50:120]//2+64
    assert inspect(image,alt,box)['disposition']=='inspect-manually'
    archived = HERE/'study'
    for folder in sorted(archived.glob('*/receipt.json')):
        records = review(folder.parent)
        expected = json.loads((folder.parent/'review.json').read_bytes())
        assert len(records) == len(expected)
        for current,saved in zip(records,expected):
            for key in ('flags', 'changed_pixels', 'exterior_changes', 'disposition'):
                assert current[key] == saved[key]
    assert 'structure-drift' in review(archived/'artisan-v2-metal')[1]['flags']
    print('PASS jobs, 17 refusals, no-op, blur, boundary and review policy')


if __name__=='__main__':
    main()
