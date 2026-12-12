"""Measure one direct render child with a persistent log, not aggregate child RSS.

POSIX Linux and macOS only. The caller must not concurrently reap this PID.
The result excludes descendants, Python-driver memory and system page cache.
"""
import os
import platform
import subprocess
import time

RSS_SCOPE="direct-render-process/wait4"

def rss_bytes(raw,system):
    if system not in ("Linux","Darwin"):
        raise RuntimeError("unsupported wait4 RSS units: "+system)
    if type(raw) is not int or raw<=0:
        raise RuntimeError("invalid peak RSS")
    return raw*(1 if system=="Darwin" else 1024)

def measure_render(cmd,cwd,env,log_path,timeout):
    system=platform.system()
    if system not in ("Linux","Darwin") or not hasattr(os,"wait4"):
        raise RuntimeError("render measurement requires Linux or macOS wait4")
    if timeout<=0:
        raise ValueError("timeout must be positive")
    started=time.monotonic()
    with log_path.open("xb") as log:
        child=subprocess.Popen(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        timed_out=False
        reaped=False
        def kill_reap():
            # Do not use Popen.kill()/poll(): poll can reap the child without
            # the per-PID rusage if it exits just before we send the signal.
            try:
                os.kill(child.pid,9)
            except ProcessLookupError:
                pass
            _,status,usage=os.wait4(child.pid,0)
            child.returncode=os.waitstatus_to_exitcode(status)
            return usage
        try:
            while True:
                pid,status,usage=os.wait4(child.pid,os.WNOHANG)
                if pid:
                    reaped=True
                    child.returncode=os.waitstatus_to_exitcode(status)
                    break
                remaining=timeout-(time.monotonic()-started)
                if remaining<=0:
                    timed_out=True
                    usage=kill_reap()
                    reaped=True
                    break
                time.sleep(min(.05,remaining))
        except BaseException:
            if not reaped:
                kill_reap()
            raise
    return dict(status="timeout" if timed_out else "completed" if child.returncode==0 else "runtime_failure",
                returncode=child.returncode,wall_seconds=time.monotonic()-started,
                peak_rss_bytes=rss_bytes(usage.ru_maxrss,system),
                peak_rss_scope=RSS_SCOPE)
