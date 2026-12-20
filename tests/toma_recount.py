"""Recount a recorded NEX shell exchange without executing commands from JSON."""
import argparse
import json
from pathlib import Path

import tiktoken


def recount(report):
    assert report['encoding']=='o200k_base'
    codec=tiktoken.get_encoding(report['encoding'])
    groups=report['results']
    assert set(groups)=={'stages','toma'}
    costs={}
    for route,commands in [('stages',['./lumen','./lumen','./noche','./entrega']),
                           ('toma',['./toma','./toma'])]:
        result=groups[route]
        items=result['messages']
        assert [m['command'].split()[0] for m in items]==commands
        parsed=[json.loads(m['reply']) for m in items]
        assert parsed[0]['max_unet']==0 and parsed[0]['frames']==280
        assert all(r['unet']==0 for r in parsed[1:])
        assert parsed[-1]['files']==len(report['media']) in (9,10)
        totals=[]
        for m in items:
            count=0
            for key,value in [('input','command'),('output','reply'),('stderr','diagnostics')]:
                n=len(codec.encode_ordinary(m[value]))
                assert n==m[key],(route,key,n,m[key])
                count+=n
            totals.append(count)
        costs[route]=[sum(totals),sum(totals[1:])]
        assert costs[route]==[result['with_plan'],result['render']]
    a,b=(groups[name]['messages'] for name in ('stages','toma'))
    assert a[0]['reply']==b[0]['reply'] and a[-1]['reply']==b[-1]['reply']
    assert a[0]['command'].partition(' ')[2]==b[0]['command'].partition(' ')[2]
    return costs


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    print(json.dumps(recount(json.loads(p.parse_args().report.read_bytes()))))
