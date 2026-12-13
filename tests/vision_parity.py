#!/usr/bin/env python3
"""External FP64 oracle for one *uninterrupted* NEX Vision audit stream.

The existing SD1.5 oracles remain the reference for 64 and 128. Wider
shapes use an explicit rectangular PyTorch reference with query tiling.
Never import this module from the inference path.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image
from sd15_creator_parity import (CLIP_SHA, UNET_SHA, DECODER_SHA, digest,
                                noise, compare, clip_ref, unet_ref, decoder_ref)


def check(root, log, weights):
    clip = weights / "clip-sd15.safetensors"
    unet = weights / "sd15-unet.safetensors"
    decoder = weights / "taesd_decoder.safetensors"
    assert [digest(p) for p in (clip, unet, decoder)] == [CLIP_SHA, UNET_SHA, DECODER_SHA]
    spec = json.loads((root / "vision.json").read_bytes())
    ids = json.loads((root / "tokens.json").read_bytes())
    assert len(ids["positive"]) == len(ids["negative"]) == 77
    width, height = spec["width"], spec["height"]
    assert all(64 <= n <= 512 and n % 64 == 0 for n in (width, height))
    h, w = height // 8, width // 8
    steps, scale, seed = spec["steps"], spec["guidance"], spec["seed"]
    assert 2 <= steps <= 32 and 1 <= scale <= 30 and 0 < seed < 2147483647
    compact = w == h and w in (8, 16)
    if not compact:
        from vision_reference import predict, decode

    lines = iter(log.read_text("ascii").splitlines())

    def expect(tag):
        got = next(lines)
        assert got == tag, (got[:128], tag)

    def vector(label, want):
        expect(label)
        row = next(lines)
        assert row.startswith("[") and row.endswith("]")
        got = list(map(float, row[1:-1].split()))
        if label.endswith("_TRACE"):
            assert len(got) == 96 and got[::3] == want[::3]
        return compare(got, want, label)

    expect("NEX-VISION/1")
    x = noise(seed, h*w*4)
    report = dict(schema="nex-vision-parity/1", job=spec, ids=ids, audit_sha256=digest(log),
                  reference="sd15_creator_parity" if compact else "vision_reference",
                  initial=vector("START", x), history=[], atol=1e-9, rtol=1e-8)
    ctx = {}
    for name, key in (("POS", "positive"), ("NEG", "negative")):
        if name == "NEG" and scale == 1:
            continue
        ctx[name] = clip_ref(clip, 0, ids_override=ids[key], return_values=True)
        report[key] = vector(name + "_CONTEXT", ctx[name])

    alphas = []
    lo, hi, prod = math.sqrt(.00085), math.sqrt(.012), 1.0
    for j in range(1000):
        prod *= 1 - (lo + (hi-lo)*j/999)**2
        alphas.append(prod)
    times = [(steps-1-i)*(1000//steps)+1 for i in range(steps)]
    for i, t in enumerate(times):
        expect(f"STEP {i}")
        record = dict(step=i, timestep=t)
        branches = {}
        for name in reversed(ctx):
            if compact:
                y = unet_ref(unet, 0, initial=x, context=ctx[name], timestep=t, side=h)
            else:
                y = predict(unet, x, ctx[name], t, h, w)
            record[name + "_trace"] = vector(name + "_TRACE", y[:96])
            branches[name] = y[96:]
            record[name] = vector(name + "_EPSILON", branches[name])
        e = branches["POS"]
        if scale != 1:
            e = [a + scale*(b-a) for a, b in zip(branches["NEG"], e)]
        record["epsilon"] = vector("EPSILON", e)
        at = alphas[t]
        ap = alphas[times[i+1] if i+1 < steps else 0]
        x = [math.sqrt(ap)*((v - math.sqrt(1-at)*q)/math.sqrt(at)) + math.sqrt(1-ap)*q
             for v, q in zip(x, e)]
        record["latent"] = vector("LATENT", x)
        expect("COMMIT")
        report["history"].append(record)
        print(f"OK independent step {i+1}/{steps}", flush=True)
    expect("IMAGE")
    expect("END NEX-VISION/1")
    assert next(lines, None) is None
    rgb = decoder_ref(decoder, h, latent_override=x, return_values=True) if compact else decode(decoder, x, h, w)
    expected = bytes(math.floor(255*max(0, min(1, v))+.5) for v in rgb)
    image = root / "sd15.png"
    with Image.open(image) as im:
        assert im.size == (width, height) and im.mode == "RGB"
        got = im.tobytes()
    assert len(got) == len(expected) == 3*height*width
    mismatch = sum(a != b for a, b in zip(got, expected))
    assert mismatch == 0, ("RGB mismatches", mismatch)
    report.update(status="pass", exact_rgb_bytes=len(got), png_sha256=digest(image))
    return report


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work", "audit", "weights", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    assert not a.report.exists()
    result = check(a.work, a.audit, a.weights)
    with a.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("PASS exact RGB bytes", result["exact_rgb_bytes"], result["png_sha256"])


if __name__ == "__main__":
    main()
