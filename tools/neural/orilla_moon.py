"""Scene-locked moonlight, estimated from coarse decoder responses before the turn."""
import subprocess

import cv2
import numpy as np

from dupla import HERE, fingerprint, rgb8, vector


def illuminate(a, tmp, eye, host, x, cover):
    # Averages are for feedback only, never used as the output image.
    # Guard the silhouette against leakage between subject and surroundings.
    def cells(z):
        image = rgb8(host.decode(z)[0])
        return cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA).tobytes()

    mask = np.rint(cover[0]*255).astype(np.uint8)
    (tmp/'keep.u8').write_bytes(mask.tobytes())
    program = HERE/'orilla_moon.nex'
    offset = np.zeros_like(x)
    steps = []
    for i in range(3):
        feedback = cells(x+offset)
        if not i:
            (tmp/'base.u8').write_bytes(feedback)
        (tmp/'seen.u8').write_bytes(feedback)
        raw = subprocess.check_output([a.nex, 'run', program, *map(str, eye[1:])],
                                      cwd=tmp, timeout=60)
        update = vector(raw.strip(), 16384).reshape(64, 64, 4).astype('<f4')
        offset += cv2.GaussianBlur(update, (7, 7), 1.15)[None]
        np.clip(offset, -2., 2., out=offset)
        steps.append(fingerprint(offset))
    return offset, steps
