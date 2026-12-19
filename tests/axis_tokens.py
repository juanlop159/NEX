"""Count complete requests including configuration for identical outputs."""
import json
from pathlib import Path


def cases():
    command='python3 tools/axis/direct.py --nex bin/nex-darwin-arm64 --backend metal --weights weights --cache cache --render --replay'
    parts=["'Nai Eli tren' --out station","asiente --edit station --out station-2",
           "pad --edit station-2 --out station-3"]
    root=Path(__file__).resolve().parents[1]/'tools/axis/study'
    replies=[]
    for key in ('station','station-2','station-3'):
        doc=json.loads((root/key/'result.json').read_text())
        run=doc['runs'][0]
        replies.append(dict(copied=len(run['copied']),frames=len(doc['frames']),recovered=run['first'],
                            seconds=round(run['seconds'],2),unet=run['unet']))
    return dict(separate='\n'.join(command+' '+x for x in parts),
                factored='\n'.join(['take() { '+command+' "$@"; }']+['take '+x for x in parts]),
                batch=command+" 'Nai Eli tren/asiente/pad' --out station",
                reply=json.dumps(replies,separators=(',',':')))


if __name__=='__main__':
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    texts=cases()
    print(json.dumps(dict(encoding=enc.name,text=texts,tokens={k:len(enc.encode(v))
                     for k,v in texts.items()}),indent=2))
