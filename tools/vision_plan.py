"""Weight-free SD1.5 operation census for the optional NEX host.

Counts matrix multiply-accumulates, not a wall-time or RSS estimate.
The host validates every real call independently of these calculations.
"""
from collections import Counter


def schedule(width, height, steps, guidance):
    if any(type(x) is not int or not 64 <= x <= 512 or x % 64 for x in (width, height)):
        raise ValueError("use 64..512 pixels in multiples of 64")
    if type(steps) is not int or not 2 <= steps <= 32:
        raise ValueError("steps must be 2..32")
    if type(guidance) not in (int, float) or not 1 <= guidance <= 30:
        raise ValueError("guidance must be 1..30")
    branches = 1 if guidance == 1 else 2
    stats = Counter()
    peaks = Counter()

    def peak(key, value, cap):
        if value > cap:
            raise ValueError(f"{key} exceeds host budget")
        peaks[key] = max(peaks[key], value)

    def affine(n, ci, co, k=1, stride=1):
        size = n//(stride*stride)
        row = ci*k*k
        peak("activation_elements", max(n*ci, size*co), 12*1024*1024)
        peak("weight_elements", co*row, 32*1024*1024)
        panel = 1048576//row
        peak("panels", (co+panel-1)//panel, 128)
        peak("mac_per_operation", size*co*row, 16_000_000_000)
        stats["affine"] += 1
        stats["mac"] += size*co*row

    def attention(n, nk, c, heads, cd):
        if c % heads or not 1 <= c//heads <= 256:
            raise ValueError("invalid head dimension")
        affine(n, c, c)
        affine(nk, cd, c)
        affine(nk, cd, c)
        affine(n, c, c)
        peak("queries_or_keys", max(n, nk), 4096)
        peak("score_elements", min(64, n)*nk, 64*4096)
        peak("mac_per_operation", 2*n*nk*c, 16_000_000_000)
        stats["attention"] += 1
        stats["mac"] += 2*n*nk*c

    for _ in range(12):
        attention(77, 77, 768, 12, 768)
        affine(77, 768, 3072)
        affine(77, 3072, 768)
    clip = dict(stats)
    stats.clear()

    def residual(n, ci, co):
        affine(n, ci, co, 3)
        affine(1, 1280, co)
        affine(n, co, co, 3)
        if ci != co:
            affine(n, ci, co)

    def spatial(n, c):
        affine(n, c, c)
        attention(n, n, c, 8, c)
        attention(n, 77, c, 8, 768)
        affine(n, c, 8*c)
        affine(n, 4*c, c)
        affine(n, c, c)

    h, w = height//8, width//8
    n, c = h*w, 320
    affine(1, 320, 1280)
    affine(1, 1280, 1280)
    affine(n, 4, c, 3)
    skips = [c]
    for i, out in enumerate((320, 640, 1280, 1280)):
        for _ in range(2):
            residual(n, c, out)
            c = out
            if i < 3:
                spatial(n, c)
            skips.append(c)
        if i < 3:
            affine(n, c, c, 3, 2)
            n //= 4
            skips.append(c)
    residual(n, c, c)
    spatial(n, c)
    residual(n, c, c)
    for i, out in enumerate((1280, 1280, 640, 320)):
        for _ in range(3):
            residual(n, c+skips.pop(), out)
            c = out
            if i:
                spatial(n, c)
        if i < 3:
            n *= 4
            affine(n, c, c, 3)
    affine(n, 320, 4, 3)
    unet = dict(stats)
    stats.clear()

    affine(n, 4, 64, 3)
    for level in range(3):
        for _ in range(9):
            affine(n, 64, 64, 3)
        if level < 2:
            n *= 4
            affine(n, 64, 64, 3)
    for first in range(0, 4*h, 32):
        rows = min(4*h, first+35) - max(0, first-3)
        area = 2*rows*width
        for _ in range(4):
            affine(area, 64, 64, 3)
        affine(area, 64, 3, 3)
    decoder = dict(stats)
    total = branches * (clip["mac"] + steps*unet["mac"]) + decoder["mac"]
    return dict(clip_calls=branches, unet_calls=steps*branches, decoder_calls=1,
                matrix_mac=total, per_clip=clip, per_unet=unet,
                decoder=decoder, peak_single_operation=dict(peaks))
