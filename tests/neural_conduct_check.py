"""Validate bilingual directions, reusable controls, and actor framing without ML runtimes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from conduct import CHANNELS,compile_line,expand
from portrait_cast import manifest
from neural_attention_check import reject


def check(nex):
    for actor in ('iris','sienna','cedar'):
        for es,en,mode in [('mira alrededor y sonríe','looks around and smiles','return'),
                           ('mira alrededor','looks around','glance'),('SONRIE','smiles','fixed')]:
            assert compile_line(nex,actor+' '+es+'.')==compile_line(nex,actor+' '+en)==(actor,mode)
    for text in ['iris mira','sienna smiles and','iris mira alrededor y y','Cedar sonríe y',
                 'Iris mira alrededor and smiles','Iris mira alrededor y llora','Iris looks around twice',
                 'Cedar smiles\n','Nobody smiles','Iris mira alrededor y sonríe mucho','Iris smiles now']:
        reject(compile_line,nex,text)
    print('PASS three actors, three scores, ES and EN, eleven rejected directions')
    with tempfile.TemporaryDirectory() as folder:
        f = Path(folder)/'controls.json'
        cmd = [sys.executable,'-B',str(HERE/'conduct.py'),'Cedar looks around and smiles',
               '--nex',str(nex.resolve()),'--export',str(f)]
        result = subprocess.run(cmd+['--right-first'],capture_output=True,check=True)
        info = json.loads(result.stdout)
        assert info['frames']==321 and info['unet_steps']==38 and not info['render']
        data = manifest(f)
        assert tuple(data['channels'])==CHANNELS
        original = expand(nex,manifest(HERE/'performances/return.json'))
        assert len(original['rows'])==len(data['rows'])==321
        for a,b in zip(data['rows'],original['rows']):
            assert a==[-v if i in (0,7) else v for i,v in enumerate(b)]
        for extra in [[],['--pose',folder],['--preview','2'],['--render']]:
            args = cmd if not extra else cmd[:-2]
            r = subprocess.run(args+extra,capture_output=True)
            assert r.returncode!=0 and manifest(f)==data
    print('PASS no weights for plan, exact mirrored channels, no overwrite or unintended render')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    os.environ['NEX_NO_UPDATE']='1'
    check(Path(sys.argv[1]))
