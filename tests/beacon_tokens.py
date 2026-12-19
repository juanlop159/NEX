"""Count complete equivalent command inputs and their compact stdout, excluding diagnostics."""
import json
from pathlib import Path


def cases():
    command='python3 tools/beacon/take.py --nex bin/nex-darwin-arm64 --backend metal --cache cache --weights weights --render'
    root=Path(__file__).resolve().parents[1]/'tools/beacon/study/variants'
    line=json.loads((root/'request.json').read_text())['name']
    steps=line.split('/')
    counts=[]
    cmds=[]
    parent='station'
    for i,word in enumerate(steps):
        r=json.loads((root/str(i+1)/'result.json').read_text())['runs'][0]
        assert r['first']==0 and r['count']==280 and r['unet']==0
        counts.append(280-len(r['copied']))
        name='abc'[i]
        cmds.append(f"--base {parent} '{word}' --out {name}")
        parent=name+'/1'
    def reply(numbers):
        return json.dumps(dict(new=sum(numbers),restored=0,takes=len(numbers),unet=0),separators=(',',':'))
    return dict(separate='\n'.join(command+' '+x for x in cmds),
                function='\n'.join(['take() { '+command+' "$@"; }']+['take '+x for x in cmds]),
                batch=command+" --base station '"+line+"' --out variants",
                separate_reply='\n'.join(reply([n]) for n in counts),batch_reply=reply(counts))


if __name__=='__main__':
    import tiktoken
    enc=tiktoken.get_encoding('o200k_base')
    texts=cases()
    print(json.dumps(dict(encoding=enc.name,text=texts,tokens={k:len(enc.encode(v))
                     for k,v in texts.items()}),indent=2))
