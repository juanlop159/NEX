"""Check the bundled scene against the original Actions archive, when available.
The demo itself works offline and checks all eleven inputs on every launch.
"""
from pathlib import Path
import argparse
import hashlib
from zipfile import ZipFile


def verify(archive):
    with archive.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()=='987b58c430a688a18c56eba499b4e75aca5c09be4ee12af27d34b86f58bd211e'
    root=Path(__file__).resolve().parents[1]/'tools/lumen/iria'
    data=(root/'SHA256SUMS').read_bytes()
    assert hashlib.sha256(data).hexdigest()=='86248fb6aeced557b427541f88fce319aad2f007dce54319d19ae42bf51a9121'
    names=set()
    with ZipFile(archive) as z:
        assert z.read('NEX/NEX/output/commit.txt').strip()==b'7f56831a2201541ce25e6560be390e98a03dbeef'
        for line in data.decode().splitlines():
            expected,name=line.split('  ')
            prefix={'cast':'_temp/','set':'NEX/NEX/output/'}[name.split('/')[0]]
            contents=z.read(prefix+name)
            assert contents==(root/name).read_bytes()
            assert hashlib.sha256(contents).hexdigest()==expected
            names.add(name)
    assert len(names)==11
    print('PASS 11 files from Ubuntu ARM64 run 50574183579')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    verify(parser.parse_args().archive)
