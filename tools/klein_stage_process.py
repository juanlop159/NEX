"""Bounded disk-spooled stage subprocess. No resident full context trace."""
import os
import selectors
import signal
import subprocess
import time
from klein_stage_codec import MAX_STDOUT

def invoke_stage(command,cwd,seconds,output_limit):
    if type(seconds) is not int or not 1<=seconds<=3600:raise ValueError("invalid wall budget")
    if type(output_limit) is not int or not 1<=output_limit<=MAX_STDOUT:raise ValueError("invalid stage output budget")
    limits={"stdout":output_limit,"stderr":1024*1024};sizes={"stdout":0,"stderr":0}
    env={k:os.environ[k] for k in ("PATH","HOME","TMPDIR","LANG","LC_ALL") if k in os.environ}
    env["NEX_NO_UPDATE"]="1";start=time.monotonic();reason=None
    with (cwd/"stdout.txt").open("xb") as out,(cwd/"stderr.txt").open("xb") as err:
        logs={"stdout":out,"stderr":err}
        p=subprocess.Popen(command,cwd=cwd,env=env,stdin=subprocess.DEVNULL,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
        def kill():
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
        try:
            with selectors.DefaultSelector() as sel:
                for name in logs:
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
                        name=key.data;room=limits[name]-sizes[name]
                        keep=data[:room];logs[name].write(keep);sizes[name]+=len(keep)
                        if len(data)>room:reason=name+"-budget";break
                    if reason:break
            if reason:kill()
            else:
                try:p.wait(timeout=max(0,seconds-(time.monotonic()-start)))
                except subprocess.TimeoutExpired:reason="wall-budget";kill()
        except BaseException:
            kill();raise
        finally:
            p.stdout.close();p.stderr.close();p.wait()
            for f in logs.values():f.flush();os.fsync(f.fileno())
    return dict(exit_code=p.returncode,reason=reason,seconds=time.monotonic()-start,
                stdout_bytes=sizes["stdout"],stderr_bytes=sizes["stderr"])
