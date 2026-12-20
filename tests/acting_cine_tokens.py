"""Compare plan + authorized shoot inputs. Neither benchmark starts inference."""
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

import tiktoken

from acting_cine import CASES,ROOT


def sample(brief):
    baseline=['./rueda',*brief,'--cine','--contorno']
    compact=['./cine',*brief,'-o','p']
    with tempfile.TemporaryDirectory() as name:
        job=Path(name)/'p'
        def reply(args):
            return subprocess.check_output(args,cwd=ROOT,timeout=40)
        original=reply(baseline)
        saved=reply([*compact[:-1],str(job)])
        request=json.loads((job/'job.json').read_bytes())['request']
        assert request==json.loads(original)
        summary=json.loads(saved)
        assert request['unet']==summary['budget']==58 and summary['unet']==0
        assert summary['frames']==request['plan']['frames'] and summary['seed']==request['seed']
    groups=[[baseline,baseline+['--cpu','58','-o','p']],
            [compact,['./cine','p','--cpu','58']]]
    lines=[[shlex.join(args) for args in group] for group in groups]
    result={}
    for name in ('o200k_base',):
        encoder=tiktoken.get_encoding(name)
        costs=[[len(encoder.encode_ordinary(line)) for line in pair] for pair in lines]
        result[name]=dict(inputs=costs,totals=list(map(sum,costs)))
        assert sum(costs[0])>sum(costs[1])
    return dict(commands=lines,tokens=result)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    live=CASES[0].copy()
    live[1]+=' vivo'
    print(json.dumps(dict(tiktoken=tiktoken.__version__,tests=[sample(c) for c in [*CASES,live]]),
                     ensure_ascii=False,indent=2))
