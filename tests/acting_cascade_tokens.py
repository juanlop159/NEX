"""Count input for equal cascade retakes and separate score-only auditions."""
import json
import shlex
import tiktoken

encoder=tiktoken.get_encoding('o200k_base')
line='izq15 duda der12 alerta frente calma pad gesto'
pairs={}
for label,options,compact in [('hair',['-g'],['-gr']),('audio',['--audio'],['-r','--audio'])]:
    full=['./dirige','r/noche',line,*options,'-o','t']
    short=['./dirige',*compact,'r','-o','t']
    commands=[shlex.join(c) for c in (full,short)]
    counts=[len(encoder.encode_ordinary(c)) for c in commands]
    assert counts[1]<counts[0]
    pairs[label]=dict(commands=commands,counts=counts)
print(json.dumps(dict(encoding=encoder.name,version=tiktoken.__version__,pairs=pairs)))
