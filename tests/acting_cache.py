"""Check per-picture invalidation and fail closed on foreign and damaged caches."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/acting'))
import performance
from checkpoints import Frames
from eyelid import partial


def reject(fn,*args):
    try:
        fn(*args)
    except (OSError,ValueError):
        return
    raise AssertionError('expected checkpoint refusal')


def cases(p):
    source=p/'picture.png'
    Image.new('RGB',(512,512),(73,93,137)).save(source)
    folder=p/'frames'
    args=['a'*64,dict(nex='b'*64),'cpu',dict(angle=1.4)]
    c=Frames(folder,*args)
    row=np.zeros(10)
    signal=np.zeros(5)
    def address(**edits):
        return c.slot(**dict(dict(tick=4,row=row,signal=signal,ray=None,drops=None),**edits))
    slot=address()
    for phase,expected in [(0,False),(.10,False),(.536,True),(.86,False),(1,False)]:
        bit=partial(np.float64(phase))
        assert bit is expected and (address(align=bit)!=slot)==expected
    assert len({address(tick=5),address(row=row+.1),address(signal=signal+.2),
                address(ray=np.ones(16)),address(drops=np.zeros(5)),address(align=True),
                address(transport=['a'*64,.5]),address(transport=['b'*64,.5]),
                address(transport=['b'*64,np.nextafter(.5,1.)]),slot})==10
    assert not c.load(slot,p/'skip',4)
    c.save(slot,source,4)
    reject(c.save,slot,source,4)
    c=Frames(folder,*args)
    assert c.load(slot,p/'copy.png',4) and c.used==[4] and (p/'copy.png').read_bytes()==source.read_bytes()
    reject(c.load,slot,p/'wrong',3)
    reject(Frames,folder,'c'*64,*args[1:])
    reject(Frames,folder,args[0],dict(nex='d'*64),*args[2:])
    reject(Frames,folder,*args[:3],dict(angle=2))
    link=folder/'linked'
    link.symlink_to(slot,target_is_directory=True)
    reject(c.load,link,p/'linked.png',4)
    frame=slot/'picture.png'
    frame.rename(slot/'original')
    frame.symlink_to(source)
    reject(c.load,slot,p/'bad-link',4)
    frame.rename(slot/'symlink')
    frame.write_bytes(source.read_bytes()[:128])
    reject(c.load,slot,p/'bad',4)
    assert not (p/'bad').exists() and not (p/'bad-link').exists()
    print('PASS exact cache hit, nine independent invalidations, eight refusals')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        cases(Path(tmp))
