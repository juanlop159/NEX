#!/usr/bin/env python3
"""Portable, network-free shape, parser, identity and recovery tests."""
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from vision import (KEYS, WEIGHTS, TOKENIZER, canonical, exclusive, parse, plan,
                    prefix, publish, receive, record, save, schedule, sha, tokens, verified)
from vision_io import Stream
from sd15_creator_resume import CLIP_SHA, DECODER_SHA, UNET_SHA
from clip_sd15_tokenizer_check import PINNED


def refused(fn, *args):
    try:
        fn(*args)
    except (ValueError, TypeError, KeyError, OSError, OverflowError):
        return
    raise AssertionError(f"expected refusal by {fn.__name__}")


def stream(text):
    return Stream(io.BytesIO(text.encode()), io.BytesIO())


def main():
    if not __debug__:
        raise SystemExit("enable assertions")
    assert list(WEIGHTS.values()) == [CLIP_SHA, UNET_SHA, DECODER_SHA]
    assert TOKENIZER == PINNED
    raw = (ROOT/"examples/creator/vision-check.json").read_bytes()
    job, budget = plan(raw)
    assert budget["unet_calls"] == 4 and budget["per_unet"]["attention"] == 32
    assert budget["per_clip"]["attention"] == 12 and budget["per_unet"]["affine"] == 282
    for w in range(64, 513, 64):
        for h in range(64, 513, 64):
            single = schedule(w, h, 32, 1)
            dual = schedule(w, h, 32, 7.5)
            assert single["unet_calls"] == 32 and dual["unet_calls"] == 64
            assert single["matrix_mac"]*2-dual["matrix_mac"] == single["decoder"]["mac"]
    peaks = dual["peak_single_operation"]
    assert peaks["activation_elements"] == 10485760 and peaks["score_elements"] == 262144
    assert peaks["weight_elements"] == 29491200 and peaks["panels"] == 29
    print("PASS 64 shapes x 2 guidance paths, pinned assets, graph census")
    cases = dict(width=[0, 63, 65, 64.0, True, 576], height=[65, 1024], steps=[0, 1, 33, 2.0],
                 prompt=["", "  ", [], "niño", "a"*257, "x&y", "<", ">", "\x00", "\x7f"],
                 negative=[None, "<|endoftext|>"], guidance=[True, 0, -1, 31, "7.5"],
                 schema=["", 1], seed=[0, True, 17.0, 2147483647])
    for key, values in cases.items():
        for value in values:
            refused(plan, canonical({**job, key: value}))
    for key in KEYS:
        refused(plan, canonical({k: v for k, v in job.items() if k != key}))
    for malformed in (canonical(dict(job, extra=0)), b'{"steps":3,'+raw[1:], b'[]', b'\xff',
                      raw.replace(b'7.5', b'NaN'), raw.replace(b'7.5', b'1e309'), b' '*4097):
        refused(plan, malformed)
    ids = "49406\n10\n"+"49407\n"*75
    assert tokens(stream(ids*2))["positive"] == [49406, 10]+[49407]*75
    for invalid in (ids, ids.replace("10", "49408")+ids, ids.replace("49406", "0")+ids,
                    ids.replace("49407", "3")+ids, ids[:-6]+"12\n"+ids):
        refused(tokens, stream(invalid))
    print("PASS strict JSON, bounds, ASCII and token failures")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)/"job"
        with exclusive(root, False):
            refused(lambda: exclusive(root, True).__enter__())
            require_file = root/"file"
            publish(require_file, b"a")
            refused(publish, require_file, b"b")
            assert require_file.read_bytes() == b"a"
            refused(verified, root, {"file": "0"*64})
            assert verified(root, {"file": sha(b"a")})["file"] == require_file.resolve()
        key = sha(raw)
        count = 1024
        a = [0.0]*count
        spec = "NEX-VISION/1\nSTEP 0\nLATENT\n["+" ".join(["0"]*count)+"]\n"
        for invalid in (spec, spec+"STOP\n", spec.replace("0 0", "0 NaN", 1)+"COMMIT\n",
                        spec.replace("0 0", "0", 1)+"COMMIT\n"):
            refused(receive, stream(invalid), root, job, False, 0, 1, key)
            assert not list(root.glob("step-*"))
        data = stream(spec+"COMMIT\nEND NEX-VISION/1\n")
        checksum = receive(data, root, job, False, 0, 1, key)
        data.finish()
        assert prefix(root, key, 2, count) == (1, checksum, a)
        refused(prefix, root, "f"*64, 2, count)
        first = root/"step-001.json"
        original = first.read_bytes()
        edited = parse(original)
        edited["data"]["latent"][511] = 1.0
        first.write_bytes(canonical(edited)+b"\n")
        refused(prefix, root, key, 2, count)
        first.write_bytes(original)
        second = record(checksum, 2, a)
        save(root/"step-002.json", second)
        assert prefix(root, key, 2, count) == (2, second["sha256"], a)
        first.rename(root/"step-003.json")
        refused(prefix, root, key, 3, count)
    print("PASS exclusive writes, incomplete records, changed identity, latent mutation and gap")


if __name__ == "__main__":
    main()
