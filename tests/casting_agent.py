"""Check NEX directions against actual takes. Optional o200k_base accounting."""
import argparse
from pathlib import Path
import json
import shlex
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/casting/agent'))
from shot import expand, HERE
from take import arguments
from portrait_cast import manifest


def test(nex,tokens):
    counts = []
    if tokens:
        import tiktoken
        enc = tiktoken.get_encoding('o200k_base')
    for name,line,english in [('nai','Nai calle','nai street'),('luz','Luz librería','luz bookshop'),
                              ('eli','Eli hotel','eli hotel'),('port','Eli puerto','eli port')]:
        full = expand(nex,line)
        assert full==expand(nex,english)
        a = arguments(full+['--nex',str(nex)])
        plan = manifest(HERE/'study'/name/'take.json')['plan']
        for key in ('place','side','turn','voice','rain','seed','attempts','blink','setting'):
            assert vars(a)[key]==plan[key]
        assert a.text==plan['subject'] and a.keep and not a.baseline
        if tokens:
            common = ['--nex','bin/nex-darwin-arm64','--backend','metal','--weights','weights',
                      '--assets','cache/'+line.split()[0].lower(),'--render','--mp4','--out',name]
            short = shlex.join(['python3','tools/casting/agent/shot.py',line]+common)
            long = shlex.join(['python3','tools/casting/take.py',*full,*common])
            counts.append(dict(line=line, direction=len(enc.encode(line)),short=short, long=long,
                               short_tokens=len(enc.encode(short)),long_tokens=len(enc.encode(long))))
    assert expand(nex,'Eli puerto seco piano derecha giro')==expand(nex,'eli port dry piano right turn')
    assert expand(nex,'Noa set | rain at night',[['noa',19,'adult baker in a green apron',2,3]])[2]=='rain at night'
    for line in ('Eli set','eve port','eli moon','eli port dry rain','luz hotel rain | rain','nai street piano pad'):
        try:
            expand(nex,line)
        except ValueError:
            continue
        raise AssertionError(line)
    if tokens:
        print(json.dumps(counts,indent=2,ensure_ascii=False))
    else:
        print('PASS bilingual directions, four production plans, new cast and six invalid cues')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--tokens',action='store_true')
    a = p.parse_args()
    assert __debug__
    test(a.nex,a.tokens)
