"""Local durable state location. No network, no automatic fallback.
The directory is the authoritative trajectory location, not a mirror."""
import contextlib,fcntl,os,pathlib,tempfile
def atomic_bytes(path,raw):
    path=pathlib.Path(path)
    fd,name=tempfile.mkstemp(dir=path.parent,prefix=".commit-")
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(raw); f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
        fd=os.open(path.parent,os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if os.path.exists(name): os.unlink(name)

@contextlib.contextmanager
def locked_job(work,state_dir):
    work=pathlib.Path(work).resolve(strict=True)
    state_dir=pathlib.Path(state_dir).resolve(strict=True)
    assert work.is_dir() and state_dir.is_dir()
    # Both locks: different work dirs cannot share one state concurrently,
    # and different state dirs cannot overwrite the same output directory.
    dirs=sorted({work,state_dir})
    with contextlib.ExitStack() as stack:
        for d in dirs:
            lock=stack.enter_context((d/"trajectory.lock").open("a"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Do not accidentally start a second trajectory beside a local one.
        if work!=state_dir:
            assert not (work/"trajectory.json").exists(),"local trajectory exists; use its original directory"
        yield
