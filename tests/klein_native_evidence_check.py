"""Exercise the native evidence publication contract without running a model."""
import json
from pathlib import Path
import struct
import tempfile
from unittest.mock import patch
import zlib
import klein_native_evidence as evidence
from klein_stage_codec import HEADER,spec,validate_spec
from vision_io import canonical,sha

def png(w,h):
    def chunk(kind,data):
        return struct.pack(">I",len(data))+kind+data+struct.pack(">I",zlib.crc32(kind+data))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress((b"\0"+b"\x20\x40\x60"*w)*h))+chunk(b"IEND",b"")

def refused(fn,*args):
    try:fn(*args)
    except (ValueError,OSError):return
    raise AssertionError("expected refusal")

def main():
    if not __debug__:raise SystemExit("assertions required")
    job=dict(klein=dict(steps=2,opts=[1,2],geometry=[4,6,1,8]),vae=dict(patch_width=1,patch_height=1))
    def rec(stage):
        shape=spec(job,stage,True)
        return dict(kind="f64",shape=list(shape),bytes=HEADER.size+8*validate_spec(shape),sha256="a"*64)
    context=rec(0);latents=[rec(1),rec(2)];image=png(16,16);errors=[0.,1e-16,2e-16]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);binary=root/"fixture-bin";binary.write_bytes(b"fixture")
        args=(root,binary,"run",0,30,job,{"synthetic":b"weights"},context,latents,image,image,errors)
        with patch.object(evidence,"identity",return_value=dict(binary_sha256=sha(b"fixture"),scope="mock")):
            for index,bad in ((4,31),(7,dict(context,shape=[1,2,8,0])),(8,latents[:1]),(9,image[:-1]),(11,[0.,1e-9,0.])):
                altered=list(args);altered[index]=bad;refused(evidence.export,*altered)
            assert set(root.iterdir())=={binary}
            dest=evidence.export(*args)
            report=json.loads((dest/"evidence.json").read_bytes())
            assert report["scope"].startswith("synthetic untrained") and report["selector"]==30
            assert report["image"]["sha256"]==sha(image) and report["job_sha256"]==sha(canonical(job))
            assert report["max_abs_error"]==2e-16 and report["latents"]==latents and report["context"]==context
            assert (dest/"fixture.png").read_bytes()==image
            frozen={p.name:p.read_bytes() for p in dest.iterdir()}
            refused(evidence.export,*args)
            assert {p.name:p.read_bytes() for p in dest.iterdir()}==frozen
    print("PASS completed synthetic evidence export, malformed input refusal and no overwrite")
if __name__=="__main__":main()
