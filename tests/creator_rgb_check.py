"""Localize differences between raw H.264 planes, RGB conversion and face sampling."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image

from creator_rgb import decode
from orbit_measure import obs,patch,picture


def signature(folder,native=False):
    faces=obs(folder/'decoded.jsonl')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        records=decode(folder/'film.mp4',root,146,210)
        if native:
            old=root/'legacy'
            old.mkdir()
            subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-i',folder/'film.mp4',
                            '-vf',r'select=between(n\,146\,210)','-fps_mode','passthrough',
                            '-threads','2','-start_number','146',str(old/'frame_%03d.png')],check=True)
        for k in range(146,211):
            sample=picture(root,k)
            frame=records[str(k)]
            def crop(image):
                return hashlib.sha256(patch(image,faces[k]).astype('<f8').tobytes()).hexdigest()
            frame.append(crop(sample))
            if native:
                with Image.open(picture(old,k)) as img:
                    frame.extend([hashlib.sha256(img.convert('RGB').tobytes()).hexdigest(),
                                  crop(picture(old,k))])
    return records


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path)
    p.add_argument('--native',action='store_true',help='also hash default FFmpeg RGB and patch')
    a=p.parse_args()
    print(json.dumps({name:signature(a.study/name,a.native) for name in ('station','hold')},
                     indent=2))
