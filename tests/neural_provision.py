"""Fetch only the five pinned public SD 1.5 assets for an ephemeral worker.
Requires explicit opt-in. Keep licensed weights out of builds and artifacts.
"""
import argparse
import hashlib
from pathlib import Path
import urllib.request

from clip_sd15_tokenizer_check import BASE, PINNED
from clip_sd15_check import SHA as CLIP, URL as CLIP_URL
from sd15_spatial_check import SHA as UNET, REV
from taesd_check import SHA as TAESD, URL as TAESD_URL

UNET_URL = ('https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/'
            f'resolve/{REV}/unet/diffusion_pytorch_model.fp16.safetensors')
FILES = [
    ('clip-sd15.safetensors', CLIP_URL, CLIP, 493000000),
    ('sd15-unet.safetensors', UNET_URL, UNET, 1720000000),
    ('taesd_decoder.safetensors', TAESD_URL, TAESD, 5000000),
    *[('tokenizer/'+key, BASE+'/'+key, sha, 2100000) for key,sha in PINNED.items()]
]


def copy_checked(stream, target, expected, cap):
    h = hashlib.sha256()
    total = 0
    with target.open('xb') as handle:
        try:
            while True:
                chunk = stream.read(1024*1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap:
                    raise ValueError('oversize asset')
                h.update(chunk)
                handle.write(chunk)
            if h.hexdigest() != expected:
                raise ValueError('asset digest mismatch')
        except BaseException:
            target.unlink()
            raise
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--download', type=Path, required=True)
    root = p.parse_args().download
    root.mkdir(mode=0o700, exist_ok=False)
    (root/'tokenizer').mkdir()
    for name, url, expected, cap in FILES:
        with urllib.request.urlopen(url, timeout=180) as src:
            print(name, copy_checked(src,root/name,expected,cap), expected, flush=True)


if __name__ == '__main__':
    main()
