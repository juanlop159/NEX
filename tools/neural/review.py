"""Read-only pixel diagnostics. Passing never certifies anatomy or likeness."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_image(folder, record, expected):
    if record['file'] != expected:
        raise ValueError('unexpected artifact path')
    path = folder / expected
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('artifact digest mismatch')
    with Image.open(path) as image:
        if image.format != 'PNG' or max(image.size) > 768:
            raise ValueError('invalid image')
        return np.asarray(image.convert('RGB'))


def detail_energy(crop):
    # Fix the float32 reduction order across BLAS implementations. A
    # fused dot product can change the last reported feature digit.
    weighted = crop.astype('f') * np.array([.2126, .7152, .0722], 'f')
    gray = weighted[...,0]+weighted[...,1]+weighted[...,2]
    return float(np.mean(np.abs(np.diff(gray, n=2, axis=0))) +
                 np.mean(np.abs(np.diff(gray, n=2, axis=1))))


def structural_similarity(left, right):
    # Mean SSIM over non-overlapping 8x8 luminance windows. A changed
    # texture alone can lower it. This does not identify or count faces.
    def blocks(rgb):
        gray = rgb.astype('d') @ np.array([.2126,.7152,.0722])
        n = len(gray)//8
        return gray[:n*8,:n*8].reshape(n,8,n,8).transpose(0,2,1,3).reshape(n*n,64)
    x,y = blocks(left),blocks(right)
    a,b = x.mean(axis=1),y.mean(axis=1)
    cov = ((x-a[:,None])*(y-b[:,None])).mean(axis=1)
    luminance = (2*a*b+2.55**2)/(a*a+b*b+2.55**2)
    structure = (2*cov+7.65**2)/(x.var(axis=1)+y.var(axis=1)+7.65**2)
    return float(np.mean(luminance*structure))


def inspect(base, candidate, box):
    x, y, size = box
    h,w,_ = base.shape
    if candidate.shape != base.shape or not (0 <= x <= w-size and 0 <= y <= h-size and size >= 128):
        raise ValueError('bad dimensions')
    changes = np.any(base != candidate, axis=-1)
    # The perimeter has zero blend weight and must be unchanged too.
    interior = changes[y+1:y+size-1, x+1:x+size-1]
    if changes.sum() != interior.sum():
        raise ValueError('change outside requested interior')
    margin = size//5
    core = np.s_[y+margin:y+size-margin, x+margin:x+size-margin]
    before, after = detail_energy(base[core]), detail_energy(candidate[core])
    ratio = after/before if before > 0 else None
    # Preserve coarse layout. This guard is deliberately agnostic to the
    # subject. A small change can still be anatomically wrong.
    delta = candidate[y:y+size,x:x+size].astype('f') - base[y:y+size,x:x+size]
    coarse = delta.reshape(8,size//8,8,size//8,3).mean(axis=(1,3))
    drift = float(np.sqrt(np.mean(coarse**2))/255)
    flags = []
    similarity = structural_similarity(base[core], candidate[core])
    if similarity < .40:
        flags.append('structure-drift')
    if drift > .15:
        flags.append('large-layout-change')
    if not changes.any():
        flags.append('unchanged')
    if ratio is not None and ratio < .55:
        flags.append('detail-loss')
    if ratio is not None and ratio > 2.5:
        flags.append('possible-noise')
    return dict(changed_pixels=int(changes.sum()), exterior_changes=0, detail_ratio=ratio, layout_rms=drift, core_ssim=similarity,
                flags=flags, disposition='reject' if flags else 'inspect-manually')


def review(folder):
    d = json.loads((folder/'receipt.json').read_text())
    outputs = d['outputs']
    regions = d['job']['regions']
    if len(outputs) != len(regions)+1:
        raise ValueError('missing or unexpected candidates')
    base = read_image(folder, outputs[0], 'image.png')
    if base.shape[:2] != (d['job']['height'],d['job']['width']):
        raise ValueError('wrong canvas size')
    from worker import parse_job
    job = parse_job(d['job'])
    locks = job.protect
    if job.auto_features:
        from features import resolve
        record = d.get('features',{})
        locks = resolve(record.get('frame',{}),job.width,job.height)
        if locks != record.get('boxes'):
            raise ValueError('feature bounds mismatch')
    results = []
    for i,r in enumerate(regions,1):
        candidate = read_image(folder, outputs[i], f'region-{i}.png')
        for x,y,w,h in locks:
            if not np.array_equal(base[y:y+h,x:x+w],candidate[y:y+h,x:x+w]):
                raise ValueError('change in protected pixels')
        results.append(inspect(base,candidate,r['box']))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(review(parser.parse_args().folder), indent=2))
