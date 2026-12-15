"""Exercise full-size stage transport and real subprocess supervision, no NEX required."""
import argparse
import io
from pathlib import Path
import struct
import sys
import tempfile
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_stage_codec import *
from klein_stage_process import invoke_stage

VALUES=[0.,-0.,float.fromhex("0x0.0000000000001p-1022"),
        float.fromhex("0x1.0000000000000p-1022"),-1e100,1e-100,1.2345678901234567,-3.141592653589793]

def refused(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,OSError):return
    raise AssertionError("expected refusal")

def test(root,full):
    shape=(1,512,7680,0) if full else (1,8,512,0)
    count=validate_spec(shape);vals=VALUES*512
    code=('print("NEX-KLEIN-STAGE/1")\nline='+repr("["+" ".join(map(repr,vals))+"]")+
          "\nfor _ in range("+str(count//len(vals))+"): print(line)\nprint('END NEX-KLEIN-STAGE/1')")
    result=invoke_stage([sys.executable,"-c",code],root,30,stdout_limit(shape))
    assert result["exit_code"]==0 and result["reason"] is None
    path=root/"context.f64"
    start=time.monotonic()
    with (root/"stdout.txt").open("rb") as f:info=stream_to_tensor(f,path,shape)
    assert inspect_tensor(path,shape)==info
    with path.open("rb") as f:
        assert f.read(24)==HEADER.pack(MAGIC,*shape)
        expected=struct.pack("<"+"d"*len(vals),*vals)
        for _ in range(count//len(vals)):assert f.read(len(expected))==expected
        assert not f.read(1)
    print("PASS context",result,info,"pack/check seconds",time.monotonic()-start,flush=True)
    for i,raw in enumerate((b"[nan]\n",b"[1e101]\n",b"[1e999]\n",b"[1,2]\n",
                            b"[1]\n",b"[1 2 3]\n",b"[1 2]\n"+END+b"trailing",b"["+b"1 "*66000+b"]\n")):
        refused(stream_to_tensor,io.BytesIO(START+raw+END),root/f"bad{i}",(2,1,2,1))
    refused(inspect_tensor,path,(1,shape[1],shape[2]-1,0))
    with path.open("r+b") as f:f.seek(24);f.write(struct.pack("<d",float("inf")))
    refused(inspect_tensor,path,shape)
    for i,(code,sec,limit,reason) in enumerate((
        ("import time;time.sleep(8)",1,4096,"wall-budget"),
        ('print("x"*100000)',3,4096,"stdout-budget"),
        ('import sys;print("x"*2000000,file=sys.stderr)',3,4096,"stderr-budget"),
        ("import subprocess,sys;subprocess.Popen([sys.executable,'-c',\"import time;from pathlib import Path;time.sleep(2);Path('escaped').write_text('unexpected')\"])",1,4096,"wall-budget"))):
        work=root/f"process{i}";work.mkdir()
        r=invoke_stage([sys.executable,"-c",code],work,sec,limit)
        assert r["reason"]==reason,r
        if i<3:assert r["exit_code"]!=0,r
        else:
            # The parent may already have exited successfully.
            time.sleep(2)
            assert not (work/"escaped").exists(),"descendant survived timeout"
        assert r["stdout_bytes"]<=limit and r["stderr_bytes"]<=1024*1024
        assert (work/"stdout.txt").stat().st_size==r["stdout_bytes"]
        assert (work/"stderr.txt").stat().st_size==r["stderr_bytes"]
        print("PASS process",r,flush=True)

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("--full",action="store_true");a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:test(Path(tmp),a.full)
if __name__=="__main__":main()
