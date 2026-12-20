"""Immutable per-frame checkpoints bound to a verified night, decoder and renderer."""
import hashlib
import json
import platform
import runpy
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from depth_keys import publish
from portrait_cast import manifest
from render import digest
from worker import require


def key(data):
    raw=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(raw.encode('ascii')).hexdigest()


class Frames:
    def __init__(self,folder,source,programs,backend,face):
        self.folder=folder
        self.used=[]
        if folder is None:
            return
        root=Path(__file__).resolve().parents[2]
        self.install=runpy.run_path(str(root/'entrega'))['publish']
        data=dict(version='nex-frames/1',source=source,programs=programs,face=key(face),
                  backend=backend,system=platform.system(),arch=platform.machine(),
                  numpy=np.__version__,pillow=version('Pillow'),
                  decoder=version('mlx' if backend=='metal' else 'torch'))
        if not folder.exists():
            with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
                new=Path(tmp)/'cache'
                new.mkdir()
                publish(new/'identity.json',data)
                self.install(new,folder)
        require(folder.is_dir() and not folder.is_symlink() and
                (folder/'identity.json').is_file() and manifest(folder/'identity.json')==data,
                'different checkpoint source or renderer')
        self.identity=key(data)

    def slot(self,tick,row,signal,ray,drops,align=False,transport=None):
        if self.folder is None:
            return None
        # A change of instrument or a later gesture can reuse identical visual inputs.
        binding=key([self.identity,tick,align,transport,row.tolist(),signal.tolist(),
                     ray.tolist() if ray is not None else None,
                     hashlib.sha256(drops.tobytes()).hexdigest() if drops is not None else None])
        return self.folder/f'{tick:03d}-{binding}'

    def load(self,slot,dest,tick):
        if slot is None:
            return False
        require(not slot.is_symlink(),'linked checkpoint')
        if not slot.exists():
            return False
        photo=slot/'picture.png'
        require(slot.is_dir() and photo.is_file() and not photo.is_symlink() and
                photo.stat().st_size<=1048576,'invalid checkpoint')
        doc=manifest(slot/'record.json')
        require(doc==dict(identity=self.identity,slot=slot.name,tick=tick,sha256=digest(photo)),
                'changed checkpoint')
        shutil.copyfile(photo,dest)
        require(digest(dest)==doc['sha256'],'changed checkpoint during copy')
        with Image.open(dest,formats=['PNG']) as image:
            require(image.mode=='RGB' and image.size==(512,512),'invalid frame format')
            image.verify()
        self.used.append(tick)
        return True

    def save(self,slot,dest,tick):
        if slot is None:
            return
        with tempfile.TemporaryDirectory(dir=self.folder) as tmp:
            new=Path(tmp)/'frame'
            new.mkdir()
            shutil.copyfile(dest,new/'picture.png')
            publish(new/'record.json',dict(identity=self.identity,slot=slot.name,tick=tick,sha256=digest(dest)))
            self.install(new,slot)
