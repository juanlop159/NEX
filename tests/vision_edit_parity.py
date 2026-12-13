#!/usr/bin/env python3
"""Independent FP64 oracle for an audited NEX Vision masked suffix.

The parent's committed trajectory and final RGB8 are inputs, not claims
about its own inference. Recompute all child steps across planned pauses
without resetting the reference state to a NEX result at segment boundaries.
"""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path

from PIL import Image
from clip_sd15_tokenizer_check import PINNED
from vision_parity import (CLIP_SHA, UNET_SHA, DECODER_SHA, clip_ref, compare,
                           decoder_ref, digest, unet_ref)
from vision_reference import predict, decode

WEIGHTS = {"clip-sd15.safetensors": CLIP_SHA, "sd15-unet.safetensors": UNET_SHA,
           "taesd_decoder.safetensors": DECODER_SHA}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load(path):
    return json.loads(path.read_bytes())


def tokenizer(directory):
    from transformers import CLIPTokenizer
    assert {name: digest(directory / name) for name in PINNED} == PINNED
    # transformers 5 renamed the two local-file arguments.
    vocab, merges = str(directory / "vocab.json"), str(directory / "merges.txt")
    files = (dict(vocab=vocab, merges=merges) if "vocab" in inspect.signature(CLIPTokenizer).parameters
             else dict(vocab_file=vocab, merges_file=merges))
    tok = CLIPTokenizer(**files, model_max_length=77, pad_token="<|endoftext|>")
    assert tok.vocab_size == 49408
    return tok


def trajectory(root, spec, tok, first=0):
    """Check model and prompt provenance plus the whole ordered hash chain."""
    kind, stem = ("nex-vision-edit", "edit") if first else ("nex-vision", "job")
    source = root / (stem + ".json")
    job = load(source)
    base = load(root / "input.json")
    result = load(root / "result.json")
    assert job["schema"] == kind + "/1" and base["schema"] == kind + "-input/1"
    assert result["schema"] == kind + "-result/1" and result["status"] == "rendered"
    assert base[stem + "_sha256"] == digest(source)
    assert base["weights"] == WEIGHTS and base["tokenizer"] == PINNED
    assert load(root / "vision.json") == spec
    if first:
        assert base["audit"] is True
        assert first == job["fork_after"] == base["fork_after"] == result["fork_after"]
    else:
        assert spec == {k: job[k] for k in ("width", "height", "steps", "seed", "guidance")}
    ids = {}
    for name, field in (("positive", "prompt"), ("negative", "negative")):
        ids[name] = tok(job[field], padding="max_length", max_length=77, truncation=False)["input_ids"]
        assert len(ids[name]) == 77
    assert ids == load(root / "tokens.json"), "CLIP token mismatch"
    previous = hashlib.sha256(canonical(dict(input=base, tokens=ids))).hexdigest()
    assert result["identity"] == previous
    width, height, steps = spec["width"], spec["height"], spec["steps"]
    assert result["dimensions"] == [width, height] and result["steps"] == steps
    assert result["png_sha256"] == digest(root / "sd15.png")
    indices = range(first+1, steps+1)
    assert sorted(root.glob("step-*.json")) == [root / f"step-{i:03}.json" for i in indices]
    latents = {}
    for i in indices:
        path = root / f"step-{i:03}.json"
        z = load(path)["data"]["latent"]
        assert len(z) == width*height//16 and all(type(v) is float and math.isfinite(v) for v in z)
        data = dict(previous=previous, step=i, latent=z)
        previous = hashlib.sha256(canonical(data)).hexdigest()
        assert path.read_bytes() == canonical(dict(data=data, sha256=previous)) + b"\n", path
        latents[i] = z
    assert previous == result["final_step_sha256"]
    return ids, latents


def raster(path, width, height):
    with Image.open(path) as im:
        assert im.format == "PNG" and im.mode == "RGB" and im.size == (width, height)
        assert "transparency" not in im.info and path.read_bytes()[24:26] == bytes((8, 2)), "expected RGB8"
        return im.tobytes()


def pool(gray, width, height):
    # One maximum per aligned 8x8 square, broadcast in HWC order.
    assert len(gray) == width*height and width % 8 == height % 8 == 0
    cells = [max(max(gray[y*width+x:y*width+x+8]) for y in range(top, top+8))
             for top in range(0, height, 8) for x in range(0, width, 8)]
    return [m for m in cells for _ in range(4)]


def composite(parent, candidate, gray):
    assert len(candidate) == len(parent) == 3*len(gray)
    assert all(math.isfinite(v) for v in candidate)
    decoded = bytes(math.floor(255*max(0, min(1, v))+.5) for v in candidate)
    return bytes((a*(255-gray[i//3]) + b*gray[i//3] + 127)//255
                 for i, (a, b) in enumerate(zip(parent, decoded)))


def segments(root, first, steps, branches):
    """Only a complete suffix can be followed by decoder-only replay."""
    attempts = [(load(p), p.parent) for p in root.glob("attempt-*/attempt.json")]
    assert 0 < first < steps and branches in (1, 2)
    for run, directory in sorted(attempts, key=lambda pair: pair[0]["first"]):
        assert run["attempt"] == directory.name
        for field in ("first", "end", "unet_calls", "clip_calls"):
            assert type(run[field]) is int, ("invalid attempt field", field)
        assert first == run["first"], ("missing or overlapping denoising history", first, run["first"])
        end = run["end"]
        assert first < end <= steps or first == end == steps, "invalid segment range"
        assert run["clip_calls"] == (branches if first < end else 0), "wrong CLIP count"
        assert run["unet_calls"] == (end-first)*branches, "wrong U-Net count"
        log = directory / "render.stdout.txt"
        metrics = load(directory / "render.metrics.json")
        assert metrics == run["render"] and type(metrics["exit_code"]) is int and metrics["exit_code"] == 0
        assert digest(log) == metrics["stdout_sha256"], "render log hash mismatch"
        yield first, end, log
        first = end
    assert first == steps, "missing completed denoising history"


class Audit:
    def __init__(self, log):
        self.lines = iter(log.read_text("ascii").splitlines())

    def expect(self, tag):
        got = next(self.lines, None)
        assert got == tag, (str(got)[:128], tag)

    def vector(self, label, want, exact=None):
        self.expect(label)
        row = next(self.lines, None)
        assert row and row.startswith("[") and row.endswith("]"), ("invalid vector", label)
        got = list(map(float, row[1:-1].split()))
        if label.endswith("_TRACE"):
            assert len(got) == 96 and got[::3] == want[::3]
        if exact is not None:
            assert canonical(got) == canonical(exact), label + " differs from checkpoint"
        return compare(got, want, label)

    def finish(self, image):
        if image:
            self.expect("IMAGE")
        self.expect("END NEX-VISION/1")
        assert next(self.lines, None) is None, "trailing audit data"


def advance(x, epsilon, at, ap, source, opacity):
    assert len(x) == len(epsilon) == len(source) == len(opacity)
    result = []
    for v, q, p, m in zip(x, epsilon, source, opacity):
        clean = (v - math.sqrt(1-at)*q)/math.sqrt(at)
        trial = math.sqrt(ap)*clean + math.sqrt(1-ap)*q
        result.append(p if m == 0 else trial if m == 255 else p + (m/255)*(trial-p))
    return result


def check(parent, mask, out, weights, tokenizer_dir):
    spec = load(parent / "vision.json")
    width, height = spec["width"], spec["height"]
    steps, scale = spec["steps"], spec["guidance"]
    assert all(64 <= n <= 512 and n % 64 == 0 for n in (width, height))
    assert 2 <= steps <= 32 and 1 <= scale <= 30 and 0 < spec["seed"] < 2147483647
    edit, base = load(out / "edit.json"), load(out / "input.json")
    k = edit["fork_after"]
    assert type(k) is int and 1 <= k < steps
    assert edit["parent_result_sha256"] == base["parent_result_sha256"] == digest(parent / "result.json")
    assert base["parent_identity"] == load(parent / "result.json")["identity"]
    assert base["mask_sha256"] == digest(mask) == digest(out / "mask.png")
    rgb = raster(mask, width, height)
    gray = rgb[::3]
    assert gray == rgb[1::3] == rgb[2::3]
    opacity = pool(gray, width, height)
    original, actual = [raster(root / "sd15.png", width, height) for root in (parent, out)]
    protected = changed = 0
    for i, m in enumerate(gray):
        same = actual[3*i:3*i+3] == original[3*i:3*i+3]
        if not m:
            assert same, ("protected RGB changed", i % width, i // width)
            protected += 1
        changed += not same

    tok = tokenizer(tokenizer_dir)
    old_ids, source = trajectory(parent, spec, tok)
    ids, committed = trajectory(out, spec, tok, first=k)
    runs = list(segments(out, k, steps, 1 if scale == 1 else 2))
    assert {name: digest(weights / name) for name in WEIGHTS} == WEIGHTS
    clip = weights / "clip-sd15.safetensors"
    unet = weights / "sd15-unet.safetensors"
    decoder = weights / "taesd_decoder.safetensors"
    h, w = height//8, width//8
    compact = w == h and w in (8, 16)
    report = dict(schema="nex-vision-edit-parity/1", job=spec, fork_after=k,
                  parent_result_sha256=base["parent_result_sha256"], mask_sha256=base["mask_sha256"],
                  result_sha256=digest(out / "result.json"), edit_sha256=base["edit_sha256"],
                  token_ids=ids, changed_tokens={key: ids[key] != old_ids[key] for key in ids},
                  reference="sd15_creator_parity" if compact else "vision_reference",
                  protected_pixels=protected, partial_pixels=sum(0 < m < 255 for m in gray),
                  changed_pixels=changed, protected_latent_values=opacity.count(0),
                  segments=[], history=[], decode_only_attempts=0, atol=1e-9, rtol=1e-8)
    contexts = {"POS": clip_ref(clip, 0, ids_override=ids["positive"], return_values=True)}
    if scale != 1:
        contexts["NEG"] = clip_ref(clip, 0, ids_override=ids["negative"], return_values=True)
    # Full training schedule, indexed by the *original* step count and index.
    # terminal_one=0 uses alpha[0] for the final DDIM update.
    alphas = []
    lo, hi, prod = math.sqrt(.00085), math.sqrt(.012), 1.0
    for j in range(1000):
        prod *= 1 - (lo + (hi-lo)*j/999)**2
        alphas.append(prod)
    times = [(steps-1-i)*(1000//steps)+1 for i in range(steps)] + [0]
    x = source[k]
    for first, end, log in runs:
        audit = Audit(log)
        audit.expect("NEX-VISION/1")
        run = dict(first=first, end=end, audit_sha256=digest(log))
        run["start"] = audit.vector("START", x, exact=source[k] if first == k else committed[first])
        # The last committed START must also match the independent state.
        # A decoder replay emits no contexts and must never reset x.
        if first == end:
            report["decode_only_attempts"] += 1
        else:
            for name, context in contexts.items():
                run[name] = audit.vector(name+"_CONTEXT", context)
        for i in range(first, end):
            t = times[i]
            audit.expect(f"STEP {i}")
            record = dict(step=i, timestep=t)
            branches = {}
            for name in reversed(contexts):
                y = (unet_ref(unet, 0, initial=x, context=contexts[name], timestep=t, side=h)
                     if compact else predict(unet, x, contexts[name], t, h, w))
                record[name+"_trace"] = audit.vector(name+"_TRACE", y[:96])
                branches[name] = y[96:]
                record[name] = audit.vector(name+"_EPSILON", branches[name])
            e = branches["POS"]
            if scale != 1:
                e = [a + scale*(b-a) for a, b in zip(branches["NEG"], e)]
            record["epsilon"] = audit.vector("EPSILON", e)
            x = advance(x, e, alphas[t], alphas[times[i+1]], source[i+1], opacity)
            record["latent"] = audit.vector("LATENT", x, exact=committed[i+1])
            assert all(m or a == b for m, a, b in zip(opacity, committed[i+1], source[i+1])), i
            audit.expect("COMMIT")
            report["history"].append(record)
            print(f"OK independent edit step {i+1}/{steps}", flush=True)
        audit.finish(end == steps)
        report["segments"].append(run)
    assert len(report["history"]) == steps-k, "missing independent DDIM steps"
    candidate = (decoder_ref(decoder, h, latent_override=x, return_values=True)
                 if compact else decode(decoder, x, h, w))
    expected = composite(original, candidate, gray)
    mismatch = sum(a != b for a, b in zip(actual, expected))
    assert mismatch == 0, ("RGB mismatches", mismatch)
    report.update(status="pass", exact_rgb_bytes=len(actual), rgb_mismatches=mismatch,
                  png_sha256=digest(out / "sd15.png"))
    return report


def main():
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "mask", "out", "weights", "tokenizer", "report"):
        parser.add_argument("--"+name, type=Path, required=True)
    a = parser.parse_args()
    assert not a.report.exists()
    result = check(a.parent, a.mask, a.out, a.weights, a.tokenizer)
    with a.report.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("PASS exact RGB bytes", result["exact_rgb_bytes"], "protected pixels", result["protected_pixels"])


if __name__ == "__main__":
    main()
