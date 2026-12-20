"""Compare the three passes on the fixed ARM64 take to raw M4 frames."""
import argparse
import json
from pathlib import Path

from lumen_rgb import key, raw, receipt, table

FIXTURE = Path(__file__).resolve().parents[1] / 'tools/lumen/measurements/emitter-study'


def compare(folder, name, reference):
    doc = receipt(folder)
    method = doc['identity']['continuity']
    assert method['version'] == 'nex-eyes/1'
    assert not method['lids_only']
    assert method['skin'] is (name == 'skin')
    assert method['cornea'] is (name == 'lens')
    for k in ('parent', 'control', 'input', 'frames'):
        assert method[k] == reference[k], (name, k)
    assert doc['audio']['stems'] == reference['stems'], (name, 'audio')
    expected = table(FIXTURE, name + '.sha256')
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
    for name in ('eyes', 'skin', 'lens', 'trace'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    ref = json.loads((FIXTURE/'source.json').read_bytes())
    rgb = {k: compare(getattr(args, k), k, ref[k]) for k in ('eyes', 'skin', 'lens')}
    report = dict(rgb=rgb, stages=stages(args.trace))
    print(json.dumps(report, separators=(',', ':')))
    return 3 if any(row['different'] for row in rgb.values()) else 0


if __name__ == '__main__':
    raise SystemExit(main())
