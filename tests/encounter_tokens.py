"""Count direction text and full CLI input separately. Excludes replies, tool wrappers and model inference."""
import argparse
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/encounter'))
from agent.variants import expand
import movie as m

SHORT='Nai Eli reencuentro'
LONG='Nai y Eli se reencuentran en el andén bajo la lluvia'
ENGLISH='Nai and Eli reunite at the station in the rain'
BATCH='Nai Eli reencuentro / adiós / seco cuerdas'
SINGLES=[SHORT,'Nai Eli adiós','Nai Eli reencuentro seco cuerdas']


def cases(nex):
    jobs=expand(nex,BATCH)
    assert jobs==[m.program(nex,line) for line in SINGLES]
    assert jobs[0]==m.program(nex,LONG)==m.program(nex,ENGLISH)
    output={'short':SHORT,'sentence':LONG,'job':m.packed(jobs[0]),'series':BATCH}
    flags=['--nex','bin/nex-darwin-arm64','--render']
    pic=['--backend','metal','--weights','weights','--cache','cache','--replay']
    def call(line,options,out,batch=False):
        script='tools/encounter/'+('agent/variants.py' if batch else 'movie.py')
        return shlex.join(['python3',script,line,*flags,*options,'--out',out])
    for name,line in [('short',SHORT),('sentence',LONG)]:
        output[name+'_cli']=call(line,pic+['--mp4'],'film')
    for label,extra in [('photos',pic+['--preview','73','181','213','279']),
                        ('sound',['--audio']),('films',pic+['--mp4'])]:
        output[label+'_series']=call(BATCH,extra,'takes',True)
        output[label+'_singles']='\n'.join(call(line,extra,'take'+str(i),label=='sound')
                                             for i,line in enumerate(SINGLES))
    return output


if __name__=='__main__':
    import tiktoken
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    if not __debug__:
        raise SystemExit('enable assertions')
    values=cases(parser.parse_args().nex)
    enc=tiktoken.get_encoding('o200k_base')
    print(json.dumps(dict(encoding=enc.name,text=values,
                          counts={k:len(enc.encode(v)) for k,v in values.items()}),indent=2,ensure_ascii=False))
