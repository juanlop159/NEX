"""Count successful CLI exchanges for the same checked MP4 and mix. Optional tiktoken."""
import argparse
import json
from pathlib import Path
import shlex

import tiktoken


def count(samples,enc):
    data=[]
    for command,reply in samples:
        incoming=len(enc.encode(command))
        outgoing=len(enc.encode(reply))
        data.append(dict(command=command,input=incoming,output=outgoing,total=incoming+outgoing))
    return dict(calls=data,total=sum(q['total'] for q in data))


def measure(old,new,enc):
    a,b=count(old,enc),count(new,enc)
    return dict(steps=a,action=b,reduction=round(100*(1-b['total']/a['total']),2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('logs',type=Path)
    p.add_argument('--local',nargs=5,metavar=('SHOOT','TAKE','WIDE','SETS','OUT'))
    args=p.parse_args()
    enc=tiktoken.get_encoding('o200k_base')
    def read(name):
        log=args.logs/(name+'.log')
        assert (args.logs/(name+'.err')).read_bytes()==b''
        return log.read_text()
    s,t,u,v=map(read,['base-direccion','base-camara','accion','verifica'])
    proof=json.loads(read('compara'))
    assert proof['matched'] and proof['verified']==json.loads(u)==json.loads(v)
    assert all(json.loads(log)['frames']==160 for log in (s,t,u))
    short=[('./dirige -gr r -o t',s),('./plano r/noche t -qsv v -o w',t)]
    single=[('./accion r o -sv v',u)]
    result=dict(encoding=enc.name,version=tiktoken.__version__,short=measure(short,single,enc),
                with_readback=measure(short,single+[('./accion --check o',v)],enc))
    if args.local:
        r,a,w,b,o=map(shlex.quote,args.local)
        before=[(f'./dirige -gr {r} -o {a}',s),(f'./plano {r}/noche {a} -qs -v {b} -o {w}',t)]
        after=[(f'./accion {r} {o} -sv {b}',u)]
        local=measure(before,after,enc)
        for key in ('steps','action'):
            for row in local[key]['calls']:
                del row['command']
        result['paths']=local
    print(json.dumps(result))


if __name__=='__main__':
    main()
