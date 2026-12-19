"""Compare assistant CLI text and stdout with an identical three-take delivery."""
import argparse
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/duet'))
from takes import compile_list
from direction_pair import parse, m, packed, score
from plate import HERE, content

LINES=['Nai Eli taxi','Nai Eli taxi duda','Luz Nai jazz cuerdas']
BATCH='Nai Eli taxi / duda / Luz Nai jazz cuerdas'


def cases(nex,root):
    jobs=compile_list(nex,BATCH)
    assert [j['job'] for j in jobs]==[parse(nex,t) for t in LINES]
    result={}
    visual=['--render','--backend','metal','--weights','weights','--cache','cache','--replay']
    flags=['--nex','bin/nex-darwin-arm64']
    for kind,folder,args in [('wav','sound',['--audio']),('png','photos',visual+['--preview','36','61','106','120']),
                             ('mp4','batch',visual+['--mp4'])]:
        records=m.manifest(root/folder/'takes.json')
        assert [r['job'] for r in records]==[j['job'] for j in jobs]
        def command(script,text,output):
            return shlex.join(['python3','tools/duet/'+script+'.py',text,*flags,*args,'--out',output])
        # Give independent CLI calls the benefit of no extra recovery or reuse flags.
        single='\n'.join(command('scene',line,folder+str(i)) for i,line in enumerate(LINES))
        series=command('takes',BATCH,folder)
        brief=dict(output=kind,sets=0 if kind=='wav' else len(set(r['set'] for r in records)),takes=len(records))
        if kind!='wav':
            for key in ('copied','unet'):
                brief[key]=sum(r['result'][key] for r in records)
        log=(root/'batch.log').read_text().splitlines()
        assert packed(brief) in log
        result[kind]=dict(singles=single,batch=series,brief=packed(brief),verbose=packed(records))
    return result


if __name__=='__main__':
    import tiktoken
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    if not __debug__:
        raise SystemExit('enable assertions')
    text=cases(p.parse_args().nex,HERE/'study')
    enc=tiktoken.get_encoding('o200k_base')
    counts={k:{name:len(enc.encode(v)) for name,v in row.items()} for k,row in text.items()}
    print(json.dumps(dict(encoding=enc.name,counts=counts,text=text),indent=2,ensure_ascii=False))
