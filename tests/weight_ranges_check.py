"""Header-only and chunk contracts with logical offsets beyond 4 GiB."""
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("weight_ranges.nex").resolve()
    # Metadata only; the logical 4 GiB payload is not allocated here.
    bulk=ent("F32",[1073741825],0,4294967300)
    tail=ent("BF16",[4],4294967300,4294967308)
    header=checkpoint({"tail":tail,"bulk":bulk},b"")
    data=struct.pack("<HH",0xc000,1)
    with tempfile.TemporaryDirectory() as tmp:
        hp=pathlib.Path(tmp)/"range-header.bin"; dp=pathlib.Path(tmp)/"range-payload.bin"
        for mode,prefix in variants:
            hp.write_bytes(header); dp.write_bytes(data)
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=120)
            r=run(0)
            assert r.returncode==0 and r.stdout.strip()=="PASS large checkpoint range planning and finite chunk decoding",(mode,r.stdout,r.stderr)
            for n in (*range(1,10),11):
                bad=run(n)
                assert bad.returncode==1 and "weights: invalid or unsupported safetensors" in bad.stderr,(mode,n,bad.returncode,bad.stderr)
            dp.write_bytes(struct.pack("<HH",0x7f80,1))
            bad=run(10)
            assert bad.returncode==1 and "weights: invalid or unsupported safetensors" in bad.stderr,(mode,bad.stderr)
            dp.write_bytes(data)
            # Same payload length but non-contiguous descriptors.
            for broken in (
                {"bulk":bulk,"tail":ent("BF16",[4],4294967298,4294967306)},
                {"bulk":bulk,"tail":ent("BF16",[4],4294967302,4294967310)},
                {"bulk":ent("F32",[137438953472,2],0,4294967300),"tail":tail},
                {"bulk":bulk,"tail":ent("BF16",[4],4294967300,274877906945)},
            ):
                hp.write_bytes(checkpoint(broken,b""))
                bad=run(12)
                assert bad.returncode==1 and "weights: invalid or unsupported safetensors" in bad.stderr,(mode,broken,bad.stderr)
    print("PASS header-only range planner beyond 4 GiB; exact BF16 chunk; 15 malformed-input refusals")

if __name__=="__main__": main()
