"""Count exact minified JSON with templates already available to the executor."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from brief import encode, series


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser()
    p.add_argument('--tokens',action='store_true')
    args=p.parse_args()
    if args.tokens:
        import tiktoken
        encoder = tiktoken.get_encoding('o200k_base')
    for invalid in [{'motion':'turn','video':'edit'}, {'motion':'../turn'},
                    {'image':'daylight','scene':'{}'}, {'motion':'wave','poses':['a','b']},
                    {'motion':'wave','scene':'x','poses':['a','b']},
                    {'motion':'turn','scene':'{}{}','poses':['a','b']},
                    {'motion':'turn','scene':'{}','poses':['a','b'],'set':{'end':'z'}},
                    {'motion':'turn','scene':'{}','poses':['a',False]}]:
        try:
            series(invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
    for name in ('poses','turn','wave','sailor','control','cpu-motion','wrist','tilt','amber','guided','palm'):
        request=json.loads((ROOT/f'examples/brief/{name}.json').read_bytes())
        template=request['motion']
        job=json.loads((ROOT/f'tools/neural/motions/{template}.json').read_bytes())
        if name=='control':
            job['share']=0
        if name=='cpu-motion':
            job.update(width=256,height=256,frames=3,fps=3,steps=6)
        assert series(request)==[job]
        row=dict(name=name,frames=job['frames'])
        if args.tokens:
            full,short=[len(encoder.encode(encode(v))) for v in (job,request)]
            assert short<full
            row.update(encoding=encoder.name,job=full,brief=short,
                       saved_pct=round(100*(1-short/full),1))
            if name=='poses':
                # Equal defaults and both strings specified, with only common
                # words in the two prompts factored out by scene + poses.
                pair = {'motion':'turn','set':{'prompt':job['prompt'],'end':job['end']}}
                assert series(pair)==[job]
                n=len(encoder.encode(encode(pair)))
                row.update(explicit_pair=n,vs_pair_pct=round(100*(1-short/n),1))
        print(encode(row))


if __name__=='__main__':
    main()
