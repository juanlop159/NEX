"""Count submitted command text and the equivalent full acting score payload separately."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

import tiktoken

ROOT=Path(__file__).resolve().parents[1]
LINE='izq18 duda der16 sonriex2 frente calma piano largo'


def main(nex):
    codec=tiktoken.get_encoding('o200k_base')
    def compare(a,b):
        before,after=[len(codec.encode_ordinary(x)) for x in (a,b)]
        assert after<before
        return dict(text=[a,b],tokens=[before,after],saved_percent=round(100*(before-after)/before,1))
    full=LINE.replace('izq','left').replace('der','right').replace('sonrie','smile').replace(
        'duda','doubt').replace('frente','front').replace('calma','calm').replace('largo','long')
    def plan(line):
        out=subprocess.check_output([ROOT/'dirige',line,'--nex',nex],timeout=30)
        return json.loads(out)
    assert plan(full)==dict(plan(LINE),line=full)
    def preview(ticks):
        return './dirige puerto '+shlex.quote(LINE)+' --reflejos --foto '+ticks+' -o fotos'
    times='0,18,28,46,77,98,135,161,225,238,260,279'
    many=' && '.join(preview(k)+k for k in times.split(','))
    batch=compare(many,preview(times))
    # A native compiler output, never a claim about total assistant usage.
    from acting_plan import program
    spec,voice,notes=program(nex,LINE)
    expanded=json.dumps(dict(score=spec,voice=voice,notes=notes),separators=(',',':'))
    return dict(codec=codec.name,tiktoken=tiktoken.__version__,preview=batch,
                score_payload=compare(expanded,LINE))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    os.environ['NEX_NO_UPDATE']='1'
    print(json.dumps(main(p.parse_args().nex.resolve()),separators=(',',':')))
