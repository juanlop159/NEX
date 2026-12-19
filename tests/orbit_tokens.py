"""Redundant calls, a factored shell and one score with the same required files."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/orbit'))
from desk import score
from scene_turn import m,HERE,brief,packed

TEXT='a=Nai Eli tren/b=@a sostiene/c=Luz Nai muelle cuerdas/f=@a 40 61 132 158 217 250/g=@c 40 61 132 158 217 250/h=@b 250/m=@a music air accent resonance/n=@c music'


def cases(nex,root):
    tasks=score(nex,TEXT)
    book=m.manifest(root/'desk/book.json')
    assert tasks==[book[t['name']]['task'] for t in tasks]
    assert [t['job'] for t in tasks[:3]]==[brief(nex,line) for line in
                   ['Nai Eli tren','Nai Eli tren sostiene','Luz Nai muelle cuerdas']]
    flags='--nex bin/nex-darwin-arm64 --backend metal --cache cache --weights weights --replay'
    long='python3 tools/orbit/scene_turn.py '+flags+' --render --mp4'
    calls=["'Nai Eli tren' --out d/a","sostiene --edit d/a --out d/b","'Luz Nai muelle cuerdas' --out d/c"]
    # Brace expansion copies the same files. Do not charge the baseline for verifying hashes.
    files=['mkdir d/{f,g,h,m,n}',
       'cp d/a/frame_{040,061,132,158,217,250}.png d/f',
       'cp d/c/frame_{040,061,132,158,217,250}.png d/g',
       'cp d/b/frame_250.png d/h','cp d/a/{music,air,accent,resonance}.wav d/m','cp d/c/music.wav d/n']
    separate='\n'.join([long+' '+line for line in calls]+files)
    shell='\n'.join(['take() { '+long+' "$@"; }']+['take '+line for line in calls]+files)
    desk="python3 tools/orbit/desk.py '"+TEXT+"' "+flags+' --out d'
    logs='\n'.join(packed(book[x]['result']) for x in 'abc')
    reply=(root/'desk/desk.log').read_text().strip()
    assert json.loads(reply)==dict(films=3,photos=13,reuse=232,stems=5,unet=0,restored=0)
    return dict(separate=separate,shell=shell,desk=desk,three_replies=logs,one_reply=reply)


if __name__=='__main__':
    import tiktoken
    p=argparse.ArgumentParser()
    p.add_argument('nex',type=Path)
    if not __debug__:
        raise SystemExit('enable assertions')
    a=p.parse_args()
    text=cases(a.nex,HERE/'study')
    enc=tiktoken.get_encoding('o200k_base')
    print(json.dumps(dict(text=text,encoding=enc.name,tokens={k:len(enc.encode(v)) for k,v in text.items()}),
                     indent=2,ensure_ascii=False))
