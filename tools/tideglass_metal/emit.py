"""Emit only the reviewed Tideglass scalar functions as Metal float code."""
import hashlib
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def pinned(name, digest):
    data = (ROOT / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"Unreviewed Tideglass source: {name}")
    return data.decode()


def signature(match):
    name, args = match.groups()
    params = []
    for arg in args.split(','):
        pointer = arg == 'a' and name in ('ng_sphere','tg_sky','tg_ray','tg_trace')
        pointer |= arg == 'l' and name in ('tg_ray','tg_trace')
        kind = 'thread float *' if pointer else ('int ' if arg == 'i' else 'float ')
        params.append(kind + arg)
    if name in ('tg_ray','tg_trace'):
        params.append('float ior')
    if name in ('tg_ray','tg_trace','tg_sky'):
        params.append('bool cinema')
    return ('void' if name == 'tg_sky' else 'float') + ' ' + name + '(' + ', '.join(params) + ')'


def stars():
    # The scene only queries a threshold. A float sine hash would move
    # stars between architectures. Precompute 416 x 80 bits in binary64.
    words = []
    for y in range(80):
        for start in range(-208, 208, 32):
            word = 0
            for b in range(32):
                r = math.sin((start+b)*127.1+y*311.7)*43758.5453
                if r-math.floor(r) > 0.94:
                    word |= 1 << b
            words.append(hex(word)+'u')
    return 'constant uint stars[] = {' + ','.join(words) + '};\n' + """
float tg_rand(float x, float y) {
    int col = int(x)+208;
    if (col<0 || col>=416 || y<0 || y>=80) return 0;
    return float((stars[int(y)*13+col/32] >> (col%32)) & 1u);
}
"""


def emit():
    lens = pinned('lib/glass_sphere.nex', '1e057bbe77da3dc6b736073e1a052ac0c8d3519e86ed30f9d43d686957cabcc1')
    scene = pinned('examples/creator/tideglass.nex', '9038ed62f014a912e08c389551a75193bc2ffec520f24826a98a5ce510d86086')
    # Only trusted, hash-locked functions. Fixed scratch layout and unit
    # direction are provided by the kernel instead of host assertions.
    src = lens + '\n' + scene[scene.index('fn tg_sat'):scene.index('fn main')]
    src = re.sub(r'#.*|assert\(.*?;','',src)
    src = re.sub(r'fn (\w+)\((.*?)\)', signature, src)
    src = re.sub(r'\b(if|while) ([^{]+)\{',r'\1 (\2){',src)
    src = src.replace('let c=', 'int c=').replace('let ', 'float ')
    src = src.replace('min(1,','min(1.0f,').replace('max(0,','max(0.0f,')
    src = src.replace('0.612,1.51)', '0.612,ior)')
    src = re.sub(r'tg_ray\(a,l,([^;]+)\);',r'tg_ray(a,l,\1,ior,cinema);',src)
    src = re.sub(r'tg_sky\(a,([^;]+)\);',r'tg_sky(a,\1,cinema);',src)
    src = src.replace('float cloud=', 'float cloud=cinema ? cirrus(u,h,t) : ')
    src = src.replace('if (h>0.18', 'if (!cinema && h>0.18')
    src = (HERE / 'sky.metal').read_text() + src
    src = src[:src.index('float tg_rand')] + stars() + src[src.index('float tg_ridge'):]
    return '#include <metal_stdlib>\nusing namespace metal;\n' + src + (HERE / 'sample.metal').read_text()


if __name__ == '__main__':
    sys.stdout.write(emit())
