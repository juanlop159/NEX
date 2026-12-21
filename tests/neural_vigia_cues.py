"""Exercise bilingual NEX cues at the CLI and measure only actual command/plan text."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SHORT = './vigia Eli muelle'
LONG = ("./vigia 'adult man with short dark brown hair, short beard, charcoal wool coat' "
        "muelle --seed 2654 --scene-seed 8143 --side -1 --yaw 6 --cue 6")
SPANISH = "./vigia 'Eli en el muelle oye una campana a la derecha y vuelve'"
ENGLISH = "./vigia 'Eli at the pier hears a bell on the right and turns back.'"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    parser.add_argument('--tokens',action='store_true',help='requires tiktoken and o200k_base')
    a = parser.parse_args()
    nex = a.nex.resolve()
    with tempfile.TemporaryDirectory(prefix='vigia-line-') as d:
        def plan(command, reject=False):
            args = shlex.split(command)
            assert args.pop(0)=='./vigia'
            run = subprocess.run([sys.executable,'-B',ROOT/'vigia',*args,'--nex',nex],
                                 cwd=d,capture_output=True,text=True,timeout=45)
            if reject:
                assert run.returncode==2 and not run.stdout and 'error:' in run.stderr, command
                return
            assert run.returncode==0,run.stderr
            return run.stdout.strip()

        full = plan(SHORT)
        for cmd in (LONG,SPANISH,ENGLISH):
            assert plan(cmd)==full,cmd
        brief = plan(SHORT+' -q')
        data = json.loads(brief)
        assert data==dict(unet=70,frames=80,fps=20,yaw=6,cue=6,blink=12)
        assert data.items()<=json.loads(full).items()
        assert json.loads(plan(SHORT+' -q --bank-only'))==dict(unet=70,frames=0)
        assert json.loads(plan(SHORT+' -q --control -f0,9'))==dict(data,frames=[0,9],control=True)
        for left,right,explicit in (
            ("Luz en el andén oye una campana a la izquierda y vuelve tarde",
             "Luz at the station hears a bell on the left and turns back late","Luz anden -y-6 -t16"),
            ("Inés en el muelle escucha una campana a la derecha y vuelve pronto",
             "Ines at the pier hears a bell on the right and turns back early","Ines muelle -y6 -t2")):
            assert plan('./vigia '+shlex.quote(left))==plan('./vigia '+shlex.quote(right))==plan('./vigia '+explicit)
        bad = (SPANISH+' -t3',ENGLISH+' -y5',SPANISH.replace('derecha','derecha extra'),
               ENGLISH.replace('right','up'),SPANISH.replace('muelle','lago'),ENGLISH.replace('Eli','???'),
               SPANISH.replace('campana','✨'),SPANISH.replace(' y vuelve',''),ENGLISH.replace('pier','pier pier'))
        for cmd in bad:
            plan(cmd,True)
        assert not list(Path(d).iterdir())
        result = dict(equivalent=4,other_pairs=2,rejected=len(bad),schedule=data)
        if a.tokens:
            import tiktoken
            enc = tiktoken.get_encoding('o200k_base')
            result.update(tokenizer=enc.name,version=tiktoken.__version__,
                input_tokens={cmd:len(enc.encode(cmd)) for cmd in (LONG,SPANISH,ENGLISH,SHORT,SHORT+' -q')},
                output_tokens=dict(full=len(enc.encode(full)),brief=len(enc.encode(brief))))
        print(json.dumps(result))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    main()
