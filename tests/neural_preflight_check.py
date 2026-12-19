"""Test missing transitive imports without installing or hiding system libraries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def test(nex):
    with tempfile.TemporaryDirectory() as tmp:
        # A fresh Python process with no site packages. Import the real probe
        # and replace just its three optional dependencies with local stubs.
        root = Path(tmp)
        for name in ('numpy','safetensors','torch'):
            d = root/(name+'-1.0.dist-info')
            d.mkdir()
            (d/'METADATA').write_text(f'Name: {name}\nVersion: 1.0\n')
            (root/name).mkdir()
            (root/name/'__init__.py').touch()
        (root/'safetensors/torch.py').write_text('from packaging.version import Version\nload_file = None\n')
        cmd = [sys.executable,'-B','-S',str(ROOT/'tools/neural/probe.py'),'--backend','cpu','--nex',str(nex.resolve())]
        def run(status,*args):
            import os
            r = subprocess.run(cmd+list(args),env=dict(os.environ,PYTHONPATH=tmp),capture_output=True)
            assert r.returncode==status,r.stderr
            d = json.loads(r.stdout)
            assert not d['preflight_passed'] and d['verified']==[]
            return d
        failed = run(1,'--runtime-only')
        assert failed['missing_import']=='packaging' and failed['errors']==['missing import packaging']
        (root/'packaging').mkdir()
        (root/'packaging/__init__.py').touch()
        (root/'packaging/version.py').write_text('Version=None\n')
        passed = run(0,'--runtime-only')
        assert passed['scope']=='runtime' and not passed['errors'] and passed['missing_import'] is None
        missing = run(1,'--weights',tmp)
        assert missing['scope']=='full' and len(missing['errors'])==5
        assert all(e.startswith('missing or wrong digest') for e in missing['errors'])
    print('PASS missing packaging identified before download, separate host and five asset checks')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    test(Path(sys.argv[1]))
