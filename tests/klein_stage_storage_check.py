"""Logical budget boundary checks, with no runtime or model weights."""
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_stage_storage import usage,estimate,plan,MAX_BUDGET
from klein_stage_codec import HEADER,stdout_limit,spec

def refuse(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError("expected refusal")

def main():
    if not __debug__:raise SystemExit("assertions required")
    job={"klein":{"steps":4,"opts":[768,512],"geometry":[128,7680]},"vae":{}}
    q={"budget":{"max_png_bytes":2097152}}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);out=root/"job";out.mkdir()
        external=root/"weights";external.write_bytes(b"x"*65536)
        (out/"asset").symlink_to(external)
        (out/"old.log").write_bytes(b"x"*128)
        used,entries=usage(out)
        assert used==128+len(os.fsencode(external)) and entries==2
        e=estimate(job,q,0)
        assert e["artifact_bytes"]==HEADER.size+512*7680*8==31457304
        assert e["stdout_bytes"]==stdout_limit(spec(job,0))
        assert estimate(job,q,5)["stage_reservation_bytes"]==4096+1024**2+4*1024**2+2*2097152
        with patch("klein_stage_storage.os.statvfs") as disk:
            disk.return_value.f_bavail=10**12;disk.return_value.f_frsize=1
            limit=used+e["stage_reservation_bytes"]
            ok=plan(out,job,q,0,limit)
            assert ok["next_stage_admitted"] and not ok["remaining_success_admitted"]
            assert not plan(out,job,q,0,limit-1)["next_stage_admitted"]
            assert plan(out,job,q,6,used)["next_stage"] is None
            assert plan(out,job,q,6,used)["remaining_success_admitted"]
            disk.return_value.f_bavail=e["stage_reservation_bytes"]-1
            assert not plan(out,job,q,0,MAX_BUDGET)["next_stage_admitted"]
        (out/"attempt-stage-failed").mkdir()
        (out/"attempt-stage-failed"/"stdout.txt").write_bytes(b"y"*1000)
        assert usage(out)==(used+1000,4)
        os.mkfifo(out/"unexpected")
        refuse(usage,out)
        (out/"unexpected").unlink()
        for bad in (0,MAX_BUDGET+1,True,1.5):refuse(plan,out,job,q,0,bad)
        refuse(plan,out,job,q,7,MAX_BUDGET)
    print("PASS staged logical storage: boundary, prior attempts, linked assets, disk availability, invalid entries")
if __name__=="__main__":main()
