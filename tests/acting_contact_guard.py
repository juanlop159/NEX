"""Check refusal before spend, key lineage, shot isolation and camera replay."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def check(night,key,take,base,weights):
    reasons=[]
    def deny(error,*command):
        run=subprocess.run([sys.executable,ROOT/command[0],*command[1:]],capture_output=True,
                           text=True,timeout=45)
        assert run.returncode==2 and error in run.stderr and 'Traceback' not in run.stderr,run
        assert not (base/'out').exists()
        reasons.append(error)
    out=base/'out'
    args=json.loads((take/'result.json').read_bytes())
    assert args['matiz']['version']=='nex-contact/1'
    engine='--'+args['backend']
    deny('exactly 16','matiz',night,out,engine,'15')
    deny('exactly 16','matiz',night,out,engine,'17')
    deny('exactly 16','matiz',night,out)
    deny('use a new folder','matiz',night,key,engine,'16')
    deny('needs --cine','dirige',night,'front calm piano','--cine','-m',key,'-o',out)
    altered=base/'key'
    shutil.copytree(key,altered)
    # The verified decoder is checked before loading the mouth key. Use
    # the same input as the positive render, also in an empty runner HOME.
    def refuse(reason,folder=weights):
        deny(reason,'dirige',night,args['plan']['line'],'--cine','-m',altered,
             '--weights',folder,'--foto','0','-o',out)
    empty=base/'empty'
    empty.mkdir()
    refuse('expected the verified TAESD decoder',empty)
    receipt=altered/'result.json'
    for item,value in [('parent','0'*64),('mask','1'*64),('portrait','0'*64)]:
        doc=json.loads((key/'result.json').read_bytes())
        doc['request'][item]=value
        receipt.write_text(json.dumps(doc))
        refuse('different actor')
    shutil.copyfile(key/'result.json',receipt)
    with (altered/'rest.f32').open('ab') as f:
        f.write(b'x')
    refuse('different mouth state')
    shutil.copyfile(key/'rest.f32',altered/'rest.f32')
    with (altered/'rest.png').open('ab') as f:
        f.write(b'x')
    refuse('changed or unclosed mouth')
    (altered/'rest.png').rename(base/'saved')
    (altered/'rest.png').symlink_to(base/'saved')
    refuse('regular mouth key')
    clone=base/'take'
    clone.mkdir()
    for file in ('cue.json','film.mp4','music.wav','accent.wav','air.wav','resonance.wav'):
        shutil.copyfile(take/file,clone/file)
    shutil.copytree(take/'matiz',clone/'matiz')
    args['matiz']['trajectory']='0'*64
    (clone/'result.json').write_text(json.dumps(args))
    deny('different mouth key','plano',night,clone,'--foto','28','-o',out)
    return dict(refused=len(reasons),checks=reasons)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('night','key','take'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--weights',type=Path,default=Path.home()/'nex-sd15-pesos')
    opts=parser.parse_args()
    if not __debug__:
        parser.error('enable assertions')
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(check(opts.night,opts.key,opts.take,Path(root),opts.weights)))
