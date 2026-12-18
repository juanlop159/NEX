"""Measure only the user-to-executor JSON payload, never infer provider prices."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from brief import expand, encode, unique


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser()
    p.add_argument('--tokens',action='store_true',help='optional tiktoken, may fetch its public vocabulary')
    args = p.parse_args()
    if args.tokens:
        import tiktoken
        encoder = tiktoken.get_encoding('o200k_base')
    reject = [{'image':'../edit'}, {'image':'open','video':'edit'}, {'image':'missing'},
              {'image':'open','set':{'seed':True}}, {'image':'open','set':{'reference':'x'}},
              {'image':'open','set':{'prompt':'a'*257}}, {'video':'edit','set':{'scenes.0.clips.0.kind':'image'}},
              {'video':'edit','set':{'scenes.-1.start':0}}, {'video':'edit','set':{'scenes.12':2}}]
    for request in reject:
        try:
            expand(request)
        except ValueError:
            continue
        raise AssertionError(request)
    try:
        json.loads('{"seed":1,"seed":2}',object_pairs_hook=unique)
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate accepted')
    for name in ('hand','retry','video'):
        req=json.loads((ROOT/f'examples/brief/{name}.json').read_bytes())
        got=expand(req)
        if name=='video':
            want=json.loads((ROOT/'examples/creator/edit.json').read_bytes())
            clips=want['scenes'][0]['clips']
            clips[0]['seed']=211
            clips[2]['text']='NEX'
            clips[3]['text']='STUDY 02'
        else:
            want=json.loads((ROOT/'tools/neural/jobs/open.json').read_bytes())
            want['seed']=17 if name=='retry' else 932
            if name=='hand':
                want['prompt']='a relaxed open hand in warm window light, fingers spread against a teal wall'
        assert want==got
        full,small=encode(want),encode(req)
        record=dict(example=name,full_bytes=len(full.encode()),brief_bytes=len(small.encode()),
                    expanded_sha256=hashlib.sha256(full.encode()).hexdigest())
        if args.tokens:
            n,m=[len(encoder.encode(s)) for s in (full,small)]
            assert m<n
            record.update(encoding=encoder.name,full_tokens=n,brief_tokens=m,
                          percent_saved=round(100*(1-m/n),1))
        print(encode(record))


if __name__=='__main__':
    main()
