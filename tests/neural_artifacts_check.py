"""Check archived PNGs and rerun only the text-free NEX noise initialization.
Hashes establish artifact integrity and controlled inputs, not visual quality.
"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/neural'))
from render import HERE, Sampler, WEIGHTS, digest


def check(exe, path, tmp):
    d = json.loads((path / 'receipt.json').read_text())
    assert d['weights'] == WEIGHTS and d['initial_state'] == 'im_noise'
    assert d['sources'] == {f.name: digest(f) for f in
                             (HERE/'sample.nex', HERE/'render.py', HERE/'sd15_mlx.py')}
    assert len(d['timings']) == d['steps']
    for field in ('positive', 'negative'):
        raw = d['prompt' if field == 'positive' else field].encode('ascii')
        assert hashlib.sha256(raw).hexdigest() == d['tokenizer'][field + '_prompt_sha256']
    params = SimpleNamespace(**d, nex=exe)
    noise = Sampler(params, tmp).noise
    assert hashlib.sha256(noise.tobytes()).hexdigest() == d['noise_sha256']
    png = path / 'image.png'
    assert digest(png) == d['png_sha256']
    with Image.open(png) as image:
        assert image.format == 'PNG' and image.size == (d['width'], d['height'])
        image.verify()
    return d


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    exe = Path(sys.argv[1])
    folder = HERE / 'evidence'
    with tempfile.TemporaryDirectory() as tmp:
        results = {p.parent.name: check(exe, p.parent, Path(tmp))
                   for p in sorted(folder.glob('*/receipt.json'))}
    assert len(results) == 10
    base, adjusted = results['gioconda-main'], results['gioconda-r']
    for key in ('noise_sha256', 'prompt', 'negative', 'seed', 'guidance', 'steps',
                'sources', 'nex_sha256', 'weights', 'solver'):
        assert base[key] == adjusted[key], key
    assert base['rescale'] == 0 and adjusted['rescale'] == 0.8
    assert base['png_sha256'] != adjusted['png_sha256']
    a, b = results['harbor-main'], results['lighthouse-main']
    for key in ('noise_sha256', 'negative', 'seed', 'guidance', 'steps', 'width',
                'height', 'rescale', 'sources', 'nex_sha256', 'weights', 'solver'):
        assert a[key] == b[key], key
    assert a['prompt'] != b['prompt'] and a['png_sha256'] != b['png_sha256']
    print('PASS', len(results), 'worker receipts, PNGs and same-noise control')


if __name__ == '__main__':
    main()
