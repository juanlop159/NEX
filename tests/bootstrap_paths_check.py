"""Fast shell argument regression. Stubs check argv, not compiler correctness."""
import os
import pathlib
import shutil
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
HOSTED = '''#!/usr/bin/env python3
import os, pathlib, sys
src = pathlib.Path(os.environ['TEST_SOURCE'])
assert sys.argv[1:] == ['run', str(src.parent / 'stage0.nex')], sys.argv
assert pathlib.Path('nexc0.args').read_bytes() == ('nexc0\\n' + os.environ['TEST_TARGET'] + '\\nnexc1\\n' + str(src) + '\\n').encode()
pathlib.Path('nexc1').write_bytes(pathlib.Path(os.environ['TEST_NATIVE']).read_bytes())
'''
NATIVE = '''#!/usr/bin/env python3
import os, pathlib, sys
assert sys.argv[1:] == [os.environ['TEST_TARGET'], 'nexc2' if sys.argv[0].endswith('nexc1') else 'nexc3', os.environ['TEST_SOURCE']], sys.argv
assert os.environ.get('TEST_PREFIX', '') == os.environ['TEST_EXPECT_PREFIX']
path = pathlib.Path(sys.argv[2]); path.write_bytes(pathlib.Path(sys.argv[0]).read_bytes()); path.chmod(0o755)
'''


def main():
    if not __debug__:
        raise SystemExit('assertions required')
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name in ('plain', 'source with spaces', 'source [*] \\ literal', 'source\twith\ttabs'):
            root = pathlib.Path(tmp) / name
            boot = root / 'bootstrap'; boot.mkdir(parents=True)
            shutil.copyfile(ROOT / 'bootstrap/bootstrap.sh', boot / 'bootstrap.sh')
            src = boot / 'main.nex'; src.write_text('fixture\n')
            (boot / 'stage0.nex').touch()
            hosted = root / 'hosted nex'; hosted.write_text(HOSTED); hosted.chmod(0o755)
            native = root / 'native template'; native.write_text(NATIVE)
            for target in ('linux', 'macos'):
                for prefix in ('', 'env TEST_PREFIX=yes'):
                    out = root / 'output dir'
                    env = dict(os.environ, NEX=str(hosted), NEX_EXEC=prefix, TEST_SOURCE=str(src), TEST_TARGET=target, TEST_NATIVE=str(native), TEST_EXPECT_PREFIX='yes' if prefix else '', TEST_PREFIX='')
                    p = subprocess.run(['sh', str(boot / 'bootstrap.sh'), target, str(out)], env=env, capture_output=True, text=True, timeout=20)
                    assert p.returncode == 0, p.stdout + p.stderr
                    assert all((out / f'nexc{i}').read_bytes() == native.read_bytes() for i in (1, 2, 3))
                    count += 1
    print(f'PASS bootstrap argv: {count} shell cases, all three stages preserve source paths')


if __name__ == '__main__':
    main()
