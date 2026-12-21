"""Compare observed PNGs independently of the trajectory. No recognition model."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/neural'))
from cut_review import luma, paired
from nocturne_review import rgb, texture, match
from render import digest


def load(folder):
    rec = json.loads((folder/'dupla.json').read_bytes())
    observed = {}
    for line in (folder/'obs.jsonl').read_text().splitlines():
        row = json.loads(line)
        file = row['file']
        name = Path(file).stem
        assert file == name+'.png' and name in rec['images'] and name not in observed
        path = folder/file
        assert digest(path) == rec['images'][name]
        observed[name] = rgb(path), luma(path), row['faces']
    assert set(observed) == set(rec['images'])
    return observed


def compare(reference, other):
    a, x, left = reference
    b, y, right = other
    row = dict(faces=len(right), luma=float(y.mean()), edge_delta=float(
        np.abs(y[:, [*range(64), *range(448, 512)]]-x[:, [*range(64), *range(448, 512)]]).mean()))
    if len(left) != 1 or len(right) != 1:
        return row
    try:
        u, v = left[0], right[0]
        row['box_ratio'] = v['box'][0][2]/u['box'][0][2]
        row.update(paired(x, y, u, v))
        s, t = texture(a, u), texture(b, v)
        row['cheek'] = match(s, t)
        row['eyes'] = [float(np.corrcoef(s[:12, i:i+30].ravel(), t[:12, i:i+30].ravel())[0, 1])
                       for i in (2, 98)]
    except (ValueError, KeyError, IndexError) as e:
        row['unmeasured'] = str(e)
    return row


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', type=Path, nargs='+')
    paths = p.parse_args().folders
    data = {d.name: load(d) for d in paths}
    assert len(data) == len(paths)
    rows = {}
    for name, pictures in data.items():
        rows[name] = dict(day_luma=float(pictures['day'][1].mean()),
                          day_faces=len(pictures['day'][2]),
                          scenes={k: compare(pictures['day'], v) for k, v in pictures.items() if k != 'day'},
                          cross={k: compare(pictures['day'], v['pair']) for k, v in data.items() if name != k})
    print(json.dumps(rows, sort_keys=True, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
