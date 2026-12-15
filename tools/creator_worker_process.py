"""Bounded synchronous child invocation for an authorized execution host."""
import os
import selectors
import signal
import subprocess
import time

LIMIT=4*1024*1024

def invoke(command,cwd,seconds,limit=LIMIT):
    if type(seconds) is not int or not 1<=seconds<=3600:
        raise ValueError("invalid wall budget")
    if type(limit) is not int or not 1<=limit<=LIMIT:
        raise ValueError("invalid output budget")
    env={k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG","LC_ALL") if k in os.environ}
    env["NEX_NO_UPDATE"]="1"
    start=time.monotonic()
    p=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    result={"stdout":bytearray(),"stderr":bytearray()};reason=None
    def kill():
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
    try:
        with selectors.DefaultSelector() as sel:
            for name in result:
                stream=getattr(p,name);os.set_blocking(stream.fileno(),False)
                sel.register(stream,selectors.EVENT_READ,name)
            while sel.get_map():
                left=seconds-(time.monotonic()-start)
                if left<=0:reason="wall-budget";break
                events=sel.select(left)
                if not events:reason="wall-budget";break
                for key,_ in events:
                    try:data=os.read(key.fileobj.fileno(),65536)
                    except BlockingIOError:continue
                    if not data:sel.unregister(key.fileobj);continue
                    result[key.data].extend(data)
                    if sum(map(len,result.values()))>limit:
                        reason="output-budget";break
                if reason:break
        if reason:kill()
        else:
            try:p.wait(timeout=max(0,seconds-(time.monotonic()-start)))
            except subprocess.TimeoutExpired:reason="wall-budget";kill()
    except BaseException:
        kill();raise
    finally:
        p.stdout.close();p.stderr.close();p.wait()
    # Never retain more than the configured aggregate budget.
    out=bytes(result["stdout"][:limit])
    err=bytes(result["stderr"][:max(0,limit-len(out))])
    return dict(exit_code=p.returncode,reason=reason,seconds=time.monotonic()-start,
                stdout=out,stderr=err)
