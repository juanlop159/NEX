"""Sparse checkpoint I/O through all runtime paths, without staging chunks."""
import pathlib
import struct
import subprocess
import sys
import tempfile
from weights_check import checkpoint, ent

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("range_weights.nex").resolve()
    header=checkpoint({"tail":ent("BF16",[4],4294967300,4294967308),
                       "bulk":ent("F32",[1073741825],0,4294967300)},b"")
    tail=struct.pack("<4H",0x3f80,0xc000,1,0x4000)
    with tempfile.TemporaryDirectory() as tmp:
        path=pathlib.Path(tmp)/"sparse.safetensors"
        def write(data):
            with path.open("wb") as f:
                f.write(header)
                f.seek(len(header)+4294967300)
                f.write(data)
        for mode,prefix in variants:
            write(tail)
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=120)
            r=run(0)
            assert r.returncode==0 and r.stdout.strip()=="PASS direct VM checkpoint ranges beyond 4 GiB",(mode,r.stdout,r.stderr)
            for n,diag in ((1,"invalid argument"),(2,"invalid argument"),(3,"invalid argument"),
                           (4,"unexpected EOF"),(5,"open failed"),(6,"invalid argument"),
                           (7,"invalid path"),(8,"invalid argument"),
                           (9,"weights: invalid or unsupported safetensors")):
                r=run(n)
                assert r.returncode==1 and not r.stdout and diag in r.stderr,(mode,n,r.returncode,r.stdout,r.stderr)
            write(tail[:-1])
            r=run(10)
            assert r.returncode==1 and "weights: invalid or unsupported safetensors" in r.stderr,(mode,r.stderr)
    print("PASS full-language sparse checkpoint range I/O, 10 refusals")

if __name__=="__main__": main()
