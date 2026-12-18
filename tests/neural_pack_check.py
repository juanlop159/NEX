"""Byte-equivalent assistant jobs including custom turns. Optional tokenizer."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from brief import encode, expand, series
from pack_motion import pack


def main(tokens):
    if tokens:
        import tiktoken
        encoder = tiktoken.get_encoding('o200k_base')
        count = lambda item:len(encoder.encode_ordinary(encode(item)))
    for item in ('surface','arc','surface-cpu','custom'):
        if item=='custom':
            request = dict(motion='surface',turn=[227,230,98,-42,-88],
                           scene='{}, photograph of an adult ceramic artist in her workshop, indigo linen shirt, side window light, mottled plaster backdrop, hair tied in a bun, 85mm portrait',
                           poses=['three-quarter view','looking to the left in profile'])
        else:
            request = json.loads((ROOT/f'examples/brief/{item}.json').read_bytes())
        job = expand(request)
        small = pack('surface',job)
        assert encode(expand(small))==encode(job)
        assert len(encode(small))<=len(encode(request))
        row = dict(name=item,packed=small)
        if tokens:
            row.update(encoding=encoder.name,full=count(job),short=count(small))
            assert row['short']<row['full']
        if 'turn' in request:
            head = job['head']
            fields = {k:v for k,v in request.items() if k!='turn'}
            pair = dict(fields,views=[head['start'],head['finish']])
            assert encode(expand(pair))==encode(job)
            if tokens:
                row['two_views']=count(pair)
                assert row['short']<row['two_views']
        print(encode(row))
    for bad in [dict(motion='turn',turn=[40,60]),dict(motion='surface',turn=[False,50]),
                dict(motion='pivot',turn=[-30,-80],views=[]),dict(motion='profile',turn=[-30,-80]),
                dict(motion='surface',turn=[-30,-80],vary={'head.finish.3':[-80,-60]})]:
        try:
            series(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    try:
        pack('surface',expand({'motion':'turn'}))
    except ValueError:
        pass
    else:
        raise AssertionError('different job structure accepted')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser()
    parser.add_argument('--tokens',action='store_true')
    main(parser.parse_args().tokens)
