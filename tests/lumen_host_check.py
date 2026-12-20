"""Compare the three passes on the fixed ARM64 take to raw M4 frames."""
import argparse
import json
from pathlib import Path

from lumen_rgb import key, raw, receipt, table

FIXTURE = Path(__file__).resolve().parents[1] / 'tools/lumen/measurements/emitter-study'


def compare(folder, name, reference, wet=False):
    doc = receipt(folder)
    method = doc['identity']['continuity']
    assert method['version'] == 'nex-eyes/1'
    assert not method['lids_only']
    assert method.get('wet',False) is (wet and name=='lens')
    assert method['skin'] is (name == 'skin')
    assert method['cornea'] is (name == 'lens')
    for k in ('parent', 'control', 'input', 'frames'):
        assert method[k] == reference[k], (name, k)
    assert doc['audio']['stems'] == reference['stems'], (name, 'audio')
    if wet:
        assert method['programs']==reference['programs']
    root = FIXTURE.with_name('wet-study') if wet and name=='lens' else FIXTURE
    expected = table(root, name + '.sha256')
    changed = [k for k, sha in enumerate(expected) if key(raw(folder, doc, k)) != sha]
    return dict(equal=len(expected)-len(changed), different=changed, nex=method['nex'])


def stages(path):
    ref = json.loads((FIXTURE/'skin-trace.json').read_bytes())
    trace = json.loads(path.read_bytes())
    a, b = ref['views'], trace['views']
    assert a.keys() == b.keys() and len(a) == 7
    counts = {stage: sum(a[k][stage] == b[k][stage] for k in a)
              for stage in ('rgb', 'field', 'mask', 'log', 'deposit', 'band')}
    return dict(equal=counts, atlas=trace['material'] == ref['material'])


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wet', action='store_true',help='retain control and skin hashes, verify the wet lens')
    for name in ('eyes', 'skin', 'lens', 'trace'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    root = FIXTURE.with_name('wet-study') if args.wet else FIXTURE
    ref = json.loads((root/'source.json').read_bytes())
    rgb = {k: compare(getattr(args, k), k, ref[k],args.wet) for k in ('eyes', 'skin', 'lens')}
    report = dict(rgb=rgb, stages=stages(args.trace))
    print(json.dumps(report, separators=(',', ':')))
    return 3 if any(row['different'] for row in rgb.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
