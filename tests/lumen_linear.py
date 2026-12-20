"""Check the two 8-bit eye decoders against scalar high-precision arithmetic."""
from decimal import Decimal,localcontext
from hashlib import sha256
import json
import struct

import numpy as np

from lumen_eyes import HERE
from cap import LINEAR_RGB
import tear


def f32(x):
    return struct.unpack('<f',struct.pack('<f',x))[0]


def check():
    assert tear.LINEAR_RGB is LINEAR_RGB
    assert LINEAR_RGB.shape==(256,) and LINEAR_RGB.dtype==np.float32
    assert not LINEAR_RGB.flags.writeable and np.all(np.diff(LINEAR_RGB)>0)
    with localcontext() as ctx:
        ctx.prec=85
        exponent=Decimal.from_float(f32(2.2))
        exact=[Decimal.from_float(f32(i/255))**exponent for i in range(256)]
    expected=np.array([f32(float(x)) for x in exact],dtype='<f4')
    np.testing.assert_array_equal(LINEAR_RGB,expected)
    # All codes in varying order and length. Include unaligned views.
    rgb=np.arange(3*257,dtype=np.int64).astype('u1').reshape(257,3)
    for values in (rgb,rgb[1:],rgb[::3,::-1],rgb[::-1,2]):
        decoded=LINEAR_RGB[values]
        np.testing.assert_array_equal(np.rint(255*decoded.astype(float)**(1/2.2)),values)
    native=(np.arange(256,dtype='f')/255)**2.2
    return dict(entries=len(expected),sha256=sha256(LINEAR_RGB.astype('<f4').tobytes()).hexdigest(),
                native_differences=np.flatnonzero(native!=expected).tolist())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    print(json.dumps(check(),separators=(',',':')))
