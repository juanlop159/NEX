"""Exercise the gaze score compiler on fixed timelines without images or models."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile


SCRIPT = Path(__file__).resolve().parents[1] / 'tools/lumen/cues.nex'


def timeline():
    # Four shots, with the other speaker returning later than the lead.
    return [[int(82 <= k < 146 or k >= 211), 39.0 if k < 146 else -39.0, .04]
            for k in range(280)]


def cases():
    rows = timeline()
    turn = [1, 3, -1, -1, 75]
    beat = [0, 2, -1, -1, 100]
    first = [0, 0, 0, 8, 0]
    # The expected windows are specified independently of the NEX planner.
    yield [rows, 0, 57*2400, [first, [1, 1, 18, -1, 20], beat, turn]], [
        [0, 8, 0, 0], [8, 28, 1, 20], [47, 67, 0, 100], [146, 166, 1, 75]]
    yield [rows, 1, 671999, [turn, [0, 1, 269, -1, 0]]], [
        [211, 231, 1, 75], [259, 279, 0, 0]]
    yield [rows, 0, 57*2400-1, [beat]], [[46, 66, 0, 100]]
    yield [rows, 1, 92*2400+2399, [beat]], [[82, 102, 0, 100]]
    yield [rows, 0, 0, [[0, 1, 10, -1, 1]]], [[0, 20, 0, 1]]
    # A closed midpoint is allowed for a range with another open hold frame.
    blink = timeline()
    blink[57][2] = 1
    yield [blink, 0, 57*2400, [[0, 0, 47, 67, 100]]], [[47, 67, 0, 100]]
    solo = [[0, 0, 0] for _ in rows]
    chain = [[i%2, 0, i*8, i*8+8, 50] for i in range(13)]
    yield [solo, 0, 0, chain[:12]], [
        [i*8, i*8+8, i%2, 50] for i in range(12)]
    # The second appearance is used even if a third one follows.
    third = timeline()
    for k in range(250, 280):
        third[k][0] = 0
    yield [third, 0, 0, [turn]], [[146, 166, 1, 75]]

    # None means that neither engine may produce a score, even a prefix.
    yield [solo, 0, 0, [turn]], None
    yield [solo, 0, 0, chain], None
    yield [rows, 0, 0, []], None
    yield [rows[:-1], 0, 0, [first]], None
    yield [rows, 0, 0], None
    for role in (-1, .5, 2, True):
        yield [rows, role, 0, [first]], None
    for sample in (-1, .5, 672000):
        yield [rows, 0, sample, [first]], None
    for sample in (0, 671999, 57*2400):
        yield [blink, 0, sample, [beat]], None
    for col, value in ((0, 2), (0, .5), (1, -39.1), (1, 39.1), (2, -.01), (2, 1.01)):
        bad = timeline()
        bad[-1][col] = value
        yield [bad, 0, 0, [first]], None
    for event in (
        first[:-1], first+[0], [2, 0, 0, 8, 0], [.5, 0, 0, 8, 0],
        [1, -1, 0, 8, 0], [1, 4, -1, -1, 0], [1, 1.5, -1, -1, 0],
        [1, 0, 0.5, 10, 0], [1, 0, 0, 10.5, 0], [0, 0, -1, 8, 0],
        [1, 0, 0, 7, 0], [1, 0, 20, 8, 0], [1, 0, 75, 83, 0],
        [1, 0, 0, 146, 0], [1, 0, 82, 95, 0], [1, 0, 146, 280, 0],
        [1, 1, 9, -1, 0], [1, 1, 57, -1, 0], [1, 1, 72, -1, 0],
        [1, 1, 60, 70, 0], [1, 2, 0, -1, 0], [1, 3, -1, 0, 0],
        [1, 0, 0, 8, 101], [1, 0, 0, 8, -.1], [1, 0, 0, 8, 12.5],
        [1, 0, 0, 8, None], [1, 0, 0, 8, '5']
    ):
        yield [blink, 0, 57*2400, [event]], None
    for events in ([first, [1, 0, 7, 15, 0]], [turn, first], [turn, turn]):
        yield [rows, 0, 0, events], None
    closed = timeline()
    closed[4][2] = .040001
    closed[156][2] = .040001
    yield [closed, 0, 0, [first]], None
    yield [closed, 0, 0, [turn]], None
    # No shifting across a cut when the return shot is too short.
    short = timeline()
    short[166][0] = 1
    yield [short, 0, 0, [turn]], None


def check(exe, tmp):
    accepted = rejected = 0
    for index, (spec, expected) in enumerate(cases()):
        (tmp/'cues.json').write_text(json.dumps(spec, allow_nan=False, separators=(',', ':')))
        lines = [] if expected is None else [
            '['+' '.join(map(str, values))+']' for values in expected]
        for engine in ('run', 'interpret'):
            proc = subprocess.run([exe, engine, SCRIPT], cwd=tmp, capture_output=True,
                                  text=True, timeout=30, env=dict(os.environ, NEX_NO_UPDATE='1'))
            detail = (index, engine, proc.returncode, proc.stdout, proc.stderr)
            assert proc.stdout.splitlines() == lines, detail
            if expected is None:
                assert proc.returncode > 0 and 'assertion failed' in proc.stderr, detail
                rejected += 1
            else:
                assert proc.returncode == 0 and not proc.stderr, detail
                accepted += 1
    return dict(engines=2, accepted=accepted, rejected=rejected)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(check(args.nex.resolve(strict=True), Path(folder)), separators=(',', ':')))
