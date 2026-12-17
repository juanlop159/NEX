"""Weight-free persistent projection transport and storage contract."""
import io
import struct
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_stage_codec import HEADER,MAGIC,START,END,spec,validate_spec,stream_to_tensor,inspect_tensor
from klein_stage_storage import estimate

def refuse(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError("expected refusal")

def main():
    if not __debug__:raise SystemExit("assertions required")
    job={"klein":{"steps":4,"opts":[768,512],"geometry":[128,7680,24,128,9216,5,20]},"vae":{}}
    q={"budget":{"max_png_bytes":2097152}}
    raw=spec(job,0);projected=spec(job,0,True)
    assert raw==(1,512,7680,0) and projected==(3,512,3072,0)
    assert validate_spec(projected)==1572864
    assert estimate(job,q,0,True)["artifact_bytes"]==12582936
    assert estimate(job,q,0)["artifact_bytes"]==31457304
    assert estimate(job,q,0,True)["stage_reservation_bytes"]<estimate(job,q,0)["stage_reservation_bytes"]
    for i in range(1,6):assert spec(job,i)==spec(job,i,True)
    for bad in ((3,513,1,0),(3,1,1,1),(4,1,1,0),(3,512,8192,0)):
        refuse(validate_spec,bad)
    refuse(spec,job,0,1)
    shape=(3,2,3,0)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);file=root/"projected.f64"
        text=START+b"[0 -0 1.25 -2.5 5e-324 1e100]\n"+END
        receipt=stream_to_tensor(io.BytesIO(text),file,shape)
        assert inspect_tensor(file,shape)==receipt
        original=file.read_bytes()
        assert original==HEADER.pack(MAGIC,*shape)+struct.pack("<6d",0.,-0.,1.25,-2.5,5e-324,1e100)
        refuse(inspect_tensor,file,(1,2,3,0))
        file.write_bytes(HEADER.pack(MAGIC,1,2,3,0)+original[24:])
        refuse(inspect_tensor,file,shape)
        file.write_bytes(original)
        assert inspect_tensor(file,shape)==receipt
    print("PASS projected checkpoint identity, exact binary64 transport, storage and mode isolation")
if __name__=="__main__":main()
