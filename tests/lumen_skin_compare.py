"""Locate the first different observed buffer in two skin traces.

    python3 tests/lumen_skin_compare.py m4.json ubuntu.json

Reads #202 and #203 traces too. Missing legacy evidence stays unknown.
--gate requires common provenance, identical samples and exact hashes.
This diagnostic does not replace the final 280-frame RGB comparison.
"""
import argparse
import json
from pathlib import Path
import re


VIEWS = ('rgb', 'field', 'mask', 'log', 'deposit', 'band')
GEOMETRY = ('vertices', 'triangle', 'depth', 'rest', 'surface', 'uv', 'skin',
            'shadow', 'expression', 'gate', 'coverage', 'mask32', 'active_xy',
            'active_shadow', 'chart32')


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def validate(trace):
    material = trace['material']
    ticks = material['views']
    assert len(ticks) == len(set(ticks)) == 7
    assert all(type(k) is int and 0 <= k < 280 for k in ticks)
    assert valid_hash(material['atlas']) and 0 < material['covered'] <= 512**2
    assert set(trace['views']) == set(map(str, ticks))
    stages = set(trace['views'][str(ticks[0])])
    assert stages in (set(VIEWS), set(VIEWS) | {'gray'})
    for row in trace['views'].values():
        assert set(row) == stages and all(valid_hash(x) for x in row.values())
    if 'geometry' in trace:
        assert trace['views'].keys() <= trace['geometry'].keys()
        assert trace['source']['input'] == 'decoded-h264'
        assert all(valid_hash(trace['source'][k]) for k in ('parent','control','frames'))
        assert valid_hash(trace['programs']) and valid_hash(trace['trace_programs'])
        assert isinstance(trace['changed'],list)
        for tick, row in trace['geometry'].items():
            assert 0 <= int(tick) < 280 and str(int(tick)) == tick
            assert set(row) == set(GEOMETRY) and all(valid_hash(x) for x in row.values())


def differences(left, right, stages):
    shared = sorted(left.keys() & right.keys(), key=int)
    missing = sorted(left.keys() ^ right.keys(), key=int)
    first, changed = {}, {}
    for stage in stages:
        for tick in shared:
            if left[tick][stage] != right[tick][stage]:
                first.setdefault(tick, stage)
                changed.setdefault(stage, []).append(int(tick))
    return dict(checked=len(shared), unpaired=list(map(int, missing)),
                first=first, different=changed)


def compare(left, right):
    for trace in (left, right):
        validate(trace)
    assert left['material']['views'] == right['material']['views'], 'different selection'
    both = 'geometry' in left and 'geometry' in right
    if both:
        assert left['source'] == right['source'], 'different source film or control'
    gray = ['gray' in next(iter(t['views'].values())) for t in (left, right)]
    stages = list(VIEWS)
    if all(gray):
        stages.insert(stages.index('log'), 'gray')
    changed = [t.get('changed') for t in (left, right)]
    same_programs = None
    if both:
        same_programs = not any(changed) and all(left[k]==right[k] for k in ('programs','trace_programs'))
    return dict(same_source=True if both else None,changed=changed,
                same_programs=same_programs,
                gray_checked=all(gray),
                geometry=differences(left['geometry'], right['geometry'], GEOMETRY) if both else None,
                views=differences(left['views'], right['views'], stages),
                same_coverage=left['material']['covered']==right['material']['covered'],
                same_atlas=left['material']['atlas']==right['material']['atlas'])


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--gate', action='store_true')
    args = parser.parse_args()
    result = compare(json.loads(args.left.read_bytes()), json.loads(args.right.read_bytes()))
    print(json.dumps(result, separators=(',', ':')))
    if args.gate:
        if not all(result[k] for k in ('same_source','same_programs','same_coverage','same_atlas')):
            return 3
        if any(result[k]['different'] or result[k]['unpaired'] for k in ('geometry','views')):
            return 3
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
