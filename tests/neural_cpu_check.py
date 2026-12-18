"""Small independent FP64 checks of the portable worker with real weights."""
import sys
from pathlib import Path

from neural_metal_check import (compare, verified, clip_reference, unet_reference,
                                decoder_reference)


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    paths = verified(Path(sys.argv[1]))
    import torch
    from sd15_torch import Clip, UNet, Decoder
    torch.set_num_threads(4)
    ids = [49406, 3306, 1002] + [49407] * 74
    ctx = clip_reference(paths['clip-sd15'], 0, ids_override=ids, return_values=True)
    got = Clip(paths['clip-sd15'], 'cpu')(torch.tensor([ids]))
    compare('clip', got, ctx, 0.001, 0.00005)
    initial = [(i*7 % 53 - 26)/32 for i in range(256)]
    x = torch.tensor(initial).reshape(1, 8, 8, 4)
    ref = unet_reference(paths['sd15-unet'], 0, initial, ctx, timestep=501)[-256:]
    pred = UNet(paths['sd15-unet'], 'cpu')(x, 501., torch.tensor(ctx).reshape(1, 77, 768))
    compare('unet', pred, ref, 0.001, 0.0001)
    ref = decoder_reference(paths['taesd_decoder'], 8, initial, True)
    compare('decoder', Decoder(paths['taesd_decoder'], 'cpu')(x), ref, 0.0001, 0.00001)


if __name__ == '__main__':
    main()
