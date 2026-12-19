"""Deterministic RGB for the archived untagged 704x396 H.264 4:2:0 studies only.

The old measurements came from FFmpeg 8.1 on ARM64. Recreate the
limited-range BT.601 integer arithmetic on every host, independent of
swscale dispatch. See libswscale/yuv2rgb.c and aarch64/yuv2rgb_neon.S.
Never used for encoding or general colour management.
"""
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

WIDTH,HEIGHT=704,396
SIZE=WIDTH*HEIGHT


def rgb420(planes):
    if len(planes)!=SIZE*3//2:
        raise ValueError('incomplete picture')
    pixels=np.frombuffer(planes,dtype=np.uint8).astype(np.int32)
    luma=pixels[:SIZE].reshape(HEIGHT,WIDTH)-16
    blue,red=pixels[SIZE:].reshape(2,HEIGHT//2,WIDTH//2)-128
    # Each term is truncated separately to half-code units before
    # adding, rounding and clamping. Do not combine the green terms.
    chroma=np.stack((red*13075//4096,
                     blue*(-3209)//4096+red*(-6660)//4096,
                     blue*16525//4096),axis=-1)
    signal=luma[...,None]*9539//4096+chroma.repeat(2,0).repeat(2,1)
    return np.clip((signal+1)//2,0,255).astype('uint8')


def decode(movie,out,first=0,last=279):
    if not 0<=first<=last<280:
        raise ValueError('invalid range')
    accept=rf'select=between(n\,{first}\,{last})'
    cmd=['ffmpeg','-nostdin','-loglevel','error','-xerror','-threads','2',
         '-c:v','h264','-i',movie,'-map','0:v:0','-vf',accept,'-fps_mode','passthrough',
         '-threads','1','-pix_fmt','+yuv420p','-f','yuv4mpegpipe','pipe:1']
    hashes={}
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
        try:
            header=stream.stdout.readline(512).split()
            if header[:3]!=[b'YUV4MPEG2',b'W704',b'H396'] or b'F20:1' not in header:
                raise ValueError('unexpected geometry or timing')
            for k in range(first,last+1):
                if stream.stdout.readline(128).strip()!=b'FRAME':
                    raise ValueError('missing frame')
                raw=stream.stdout.read(SIZE*3//2)
                rgb=rgb420(raw)
                with (Path(out)/f'frame_{k:03d}.png').open('xb') as dst:
                    Image.fromarray(rgb).save(dst,format='PNG',compress_level=1)
                hashes[str(k)]=[hashlib.sha256(a).hexdigest() for a in (raw,rgb)]
            if stream.stdout.read(1) or stream.wait()!=0:
                raise ValueError('unexpected frame count or decoder failure')
        except BaseException:
            stream.kill()
            raise
    return hashes
