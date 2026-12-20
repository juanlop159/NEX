"""Count equivalent CLI requests with either fresh stages or an existing jaw."""
import runpy
import json
from pathlib import Path
import tiktoken

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    cli=runpy.run_path(str(Path(__file__).resolve().parents[1]/'actuar'))
    codec=tiktoken.get_encoding('o200k_base')
    explicit='python3 tools/lumen/jaw.py set -o menton'
    eyes=f"./ojos set --master --pestanas --mirada {cli['LEAD']} --respuesta {cli['REPLY']} -o ojos"
    sizes={}
    for name,long,short in [
        ('original',explicit+' && ./actuar set --menton menton -o cine','./actuar set -o cine'),
        ('directed',eyes+' && '+explicit+' && ./actuar set --pases ojos menton -o cine',
                    './actuar set --contraplano -o cine')]:
        a,b=[len(codec.encode_ordinary(line)) for line in [long,short]]
        assert b<a
        sizes[name]=dict(commands=[long,short],tokens=[a,b])
    print(json.dumps(dict(codec=codec.name,version=tiktoken.__version__,counts=sizes),separators=(',',':')))
