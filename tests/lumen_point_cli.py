"""Parse literal commands with the real CLI, without rendering anything."""
import contextlib
import io
from pathlib import Path
import runpy
import shlex
import sys
import tempfile
from unittest.mock import patch


def main(exe):
    root=Path(__file__).resolve().parents[1]
    parse=runpy.run_path(str(root/'ojos'))['parse']
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'preview'
        fixture=root/'tools/lumen/vera'
        def options(string):
            argv=['ojos',str(fixture/'set'),'--cache',str(fixture/'cast'),'--nex',exe,
                  '-o',str(out),*shlex.split(string)]
            with patch.object(sys,'argv',argv):
                state=vars(parse())
                state.pop('fijar')
                return state
        for p in ('8','80/-4/2','5/2/-1'):
            back=f'p{p}@regreso:65'
            expected=options(f'--pestanas --mirada p{p}@acento,{back} --respuesta {back}')
            assert options('--fijar '+p)==expected
        score=options('--mirada camara@acento,p7/1/2@regreso:0 --respuesta cerca@regreso:65')
        assert score['mirada']['points']==[[],[1,2,7]]
        assert 'points' not in score['respuesta']
        bad=['4','81','-1','08','8.1','8/0','8/5/0','8/0/3','5/2/2','8@20',
             '8 --actor eli','8 --reflejo 75','8 --mirada escena','8 --respuesta camara@acento',
             '8 --skin','8 --base x','8 --lids-only']
        for value in bad:
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    options('--fijar '+value)
                except SystemExit as exc:
                    assert exc.code==2
                else:
                    raise AssertionError(value)
        print('PASS 3 expansions, mixed cues and',len(bad),'rejections')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable Python assertions')
    main(sys.argv[1])
