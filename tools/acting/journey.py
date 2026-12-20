"""Bind verified alternate locations to the original acting and audio clock."""
from bisect import bisect_right
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

from panorama import Backdrop,Visibility,field,identity,regular
from performance import digest,require,vector

PROGRAM=Path(__file__).with_suffix('.nex')


def edit(exe,beats,lids,count,mode='run'):
    require(0<count<len(beats),'need one more arrival than changes of location')
    with tempfile.TemporaryDirectory() as td:
        (Path(td)/'journey.json').write_text(json.dumps([beats,lids,count],allow_nan=False))
        try:
            raw=subprocess.check_output([exe,mode,PROGRAM],cwd=td,timeout=30)
        except subprocess.CalledProcessError as exc:
            raise ValueError('need a complete blink between each selected pair of arrivals') from exc
    data=vector(raw.strip(),count)
    cuts=[int(k) for k in data]
    for a,k,b in zip(beats[-count-1:-1],cuts,beats[-count:],strict=True):
        require(a<k<b and lids[k]>=.86,'invalid edit')
    require(data.tolist()==cuts,'fractional edit')
    return cuts


class Journey:
    def __init__(self,view,folders,beacon=None):
        self.cuts=edit(view.exe,view.doc['plan']['beats'],view.lids,len(folders))
        self.scenes=[]
        self.beacon=None
        self.inputs={}
        scenes=[]
        seen={view.doc['stages'][2]['image']}
        for index,folder in enumerate(folders,1):
            path=regular(folder/'result.json')
            source=digest(path)
            meta,steps,face,_,_,_=identity(SimpleNamespace(nex=view.exe,source=folder))
            require(meta['parent']==view.doc['parent'] and meta['contour']==view.contour and
                    all(steps[i][k]==view.doc['stages'][i][k] for i in (0,1) for k in ('receipt','image')),
                    'different actor or pose')
            require(meta['rain']==view.doc['rain'] and meta['side']==view.doc['side'],
                    'different weather or light')
            require(steps[2]['image'] not in seen,'repeated location')
            seen.add(steps[2]['image'])
            plate=Backdrop(folder/'assets',face['rig'],meta['contour'])
            require(np.array_equal(plate.alpha,view.plate.alpha),'different contour')
            self.inputs[path]=source
            self.inputs[folder/'assets/scene/scene.png']=steps[2]['image']
            scenes.append(dict(source=source,image=steps[2]['image'],place=meta['place']))
            # Lock the camera to the performance. Its original plate remains
            # the subtraction term when exchanging premultiplied backgrounds.
            base=field(plate.background,view.camera)
            self.scenes.append((base,Visibility(plate.background,view.camera,view.inputs[3])))
            if beacon and index==beacon[0]:
                from coast import Beacon,spectrum
                from PIL import Image
                with Image.open(folder/'assets/scene/scene.png',formats=['PNG']) as image:
                    grey=np.array(image.convert('L'),dtype='f')
                waves,ticks=spectrum(view.exe,view.signals[:,2].tolist())
                self.beacon=Beacon(base,view.camera,beacon[1:],grey,waves,ticks)
                self.beacon.info.update(version='nex-beacon/1',slot=index)
        self.info=dict(version='nex-journey/1',scenes=scenes,cuts=self.cuts)
        self.check()

    def check(self):
        for path,stamp in self.inputs.items():
            regular(path,stamp)

    def frame(self,k):
        slot=bisect_right(self.cuts,k)
        if self.beacon and slot+1==self.beacon.info['slot']:
            return self.beacon.paint(k),self.scenes[slot][1]
        return self.scenes[slot] if slot<len(self.scenes) else None

    def preview(self,n):
        picks={0,n-1}
        for k in self.cuts:
            picks.update((k-1,k))
        return sorted(picks)
