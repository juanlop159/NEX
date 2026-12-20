"""Optional terminal-text measurement. Compare a paired review to four actual calls."""
import argparse
import hashlib
import json
from pathlib import Path

import tiktoken


def verify(pairs,singles):
    enc=tiktoken.get_encoding('o200k_base')
    def item(cmd,out):
        line=json.dumps(out,separators=(',',':'))
        return dict(cmd=cmd,out=line,tokens=len(enc.encode(cmd))+len(enc.encode(line)))
    solo=[]
    changed=[]
    for tick,target in [(57,'cerca@acento'),(156,'cerca@regreso:65')]:
        frames=[]
        for tag,look in [('escena','escena'),('gesto',target)]:
            path=pairs/str(tick)/tag
            alt=singles/f'{tick}-{tag}'
            a,b=[json.loads((p/'receipt.json').read_bytes()) for p in (path,alt)]
            for k in ('source','programs','inputs','rgb','files','first','focus','stop','unet'):
                assert a[k]==b[k]
            assert a['focus']==tick and a['stop']-a['first']==21 and a['unet']==0
            if tag=='escena':
                assert a['method']['fixation']==b['method']['fixation']==dict(start=-1,stop=-1,reflection=100)
            else:
                schedule=[[47,67,1,100],[146,166,1,65]]
                assert a['method']['fixation']['score']==schedule
                assert b['method']['fixation']['score']==[schedule[int(tick==156)]]
            for file in ('mix.wav','focus.png','clip.mp4'):
                data=(path/file).read_bytes()
                assert data==(alt/file).read_bytes() and hashlib.sha256(data).hexdigest()==a['files'][file]
            frames.append(a['rgb'])
            solo.append(item(f'./muestra set {tick} --video --cache cast --frames 21 --mirada {look} -o {tick}-{tag}',
                             dict(at=tick,frames=21,samples=50400,unet=0)))
        changed.append(sum(v!=frames[1][k] for k,v in frames[0].items()))
    multi=item('./muestra set partitura --video --cache cast --mirada cerca@acento,cerca@regreso:65 -o pares',
               dict(at=[57,156],changed=changed,unet=0))
    return dict(encoding=enc.name,version=tiktoken.__version__,paired=multi,single=solo,
                separate=sum(row['tokens'] for row in solo))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pairs',type=Path)
    p.add_argument('singles',type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.pairs,args.singles),separators=(',',':')))
