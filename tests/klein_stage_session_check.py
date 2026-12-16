"""Independent batch and asset identity checks using actual local files."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from klein_stage_session import AssetSession,run_batch

def stamp(path):
    s=path.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def unchanged(before):
    if any(stamp(path)!=expected for path,expected in before.items()):
        raise ValueError("asset changed")

def refuse(fn,*args):
    try:fn(*args)
    except (ValueError,OSError):return
    raise AssertionError("expected refusal")

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);directory=root/"weights";directory.mkdir()
        weight=directory/"weight";weight.write_bytes(b"weights")
        source=root/"source";source.write_bytes(b"source")
        alias=root/"alias";alias.symlink_to(directory,target_is_directory=True)
        calls=[]
        def audit(d,m,s):
            calls.append((d,m,s))
            paths={"weight":(d/"weight").resolve(strict=True)}
            before={p:stamp(p) for p in [*paths.values(),s]}
            report={"hash":hashlib.sha256(paths["weight"].read_bytes()).hexdigest()}
            return paths,before,report
        def fresh():return AssetSession(alias,b"approved",source,audit,unchanged)
        session=fresh();seen=[]
        def step():
            session.get();seen.append(len(seen));session.check()
            return dict(state="rendered" if len(seen)==4 else "paused",completed=len(seen))
        result=run_batch(6,session,step)
        assert result["state"]=="rendered" and seen==[0,1,2,3]
        assert result["batch"]["full_asset_audits"]==1 and len(calls)==1
        for stop in ("failed","interrupted","storage-refused","rendered"):
            session=fresh();seen=[]
            def stopped():
                seen.append(1)
                return dict(state=stop,completed=0)
            assert run_batch(6,session,stopped)["state"]==stop
            assert len(seen)==1 and session.audits==0
        session=fresh();seen=[]
        def paused():
            session.get();seen.append(1);return dict(state="paused",completed=len(seen))
        assert run_batch(2,session,paused)["completed"]==2 and len(seen)==2
        for bad in (0,7,True,1.5):refuse(run_batch,bad,session,paused)
        session=fresh();session.get()
        original=weight.stat();weight.write_bytes(b"WEIGHTS")
        os.utime(weight,ns=(original.st_atime_ns,original.st_mtime_ns))
        refuse(session.get);assert session.audits==1
        session=fresh();session.get()
        other=directory/"other";other.write_bytes(b"WEIGHTS")
        weight.unlink();weight.symlink_to(other)
        refuse(session.get);assert session.audits==1
        session=fresh();session.get()
        replacement=root/"replacement";replacement.mkdir()
        alias.unlink();alias.symlink_to(replacement,target_is_directory=True)
        refuse(session.get)
        alias.unlink();alias.symlink_to(directory,target_is_directory=True)
        session=fresh();session.get();source.write_bytes(b"changed")
        refuse(session.check)
        assert fresh().audits==0
    print("PASS batch bounds, one audit, stop states, same-size mutation, symlink retarget, source mutation")
if __name__=="__main__":main()
