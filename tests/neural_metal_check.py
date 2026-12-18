"""Compare the optional mixed precision worker with independent FP64 CPU implementations.
Existing reference contracts are unchanged. Only small tensors are compared here.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from clip_sd15_check import reference as clip_reference
from sd15_unet_check import reference as unet_reference
from taesd_check import reference as decoder_reference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/neural'))
from render import verified


def compare(name, got, ref, max_abs, rms):
    diff = np.asarray(got, dtype=np.float64).ravel() - np.asarray(ref)
    result = dict(component=name, values=len(diff), max_abs=float(np.max(np.abs(diff))),
                  rms=float(np.sqrt(np.mean(diff**2))))
    print(json.dumps(result))
    assert result['max_abs'] <= max_abs and result['rms'] <= rms, result


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    p = argparse.ArgumentParser()
    p.add_argument('weights', type=Path)
    paths = verified(p.parse_args().weights)
    import mlx.core as mx
    from sd15_mlx import Clip, UNet, Decoder
    mx.set_cache_limit(256 << 20)
    ids = [49406, 3306, 1002] + [49407] * 74
    ctx = clip_reference(paths['clip-sd15'], 0, ids_override=ids, return_values=True)
    got = Clip(paths['clip-sd15'])(mx.array([ids]))
    compare('clip', got, ctx, 0.001, 0.00005)
    initial = [(i*7 % 53 - 26)/32 for i in range(256)]
    x = mx.array(initial).reshape(1, 8, 8, 4)
    ref = unet_reference(paths['sd15-unet'], 0, initial, ctx, timestep=501)[-256:]
    pred = UNet(paths['sd15-unet'])(x, 501., mx.array(ctx).reshape(1,77,768).astype(mx.float16))
    compare('unet', pred, ref, 0.03, 0.01)
    ref = decoder_reference(paths['taesd_decoder'], 8, initial, True)
    compare('decoder', Decoder(paths['taesd_decoder'])(x), ref, 0.0001, 0.00001)


if __name__ == '__main__':
    main()
