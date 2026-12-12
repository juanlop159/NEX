"""Real subprocess tests for per-render RSS, failure and timeout accounting."""
import os
import pathlib
import sys
import tempfile
from render_process import measure_render,rss_bytes,RSS_SCOPE

def main():
    if not __debug__: raise SystemExit("assertions required")
    assert rss_bytes(123,"Darwin")==123
    assert rss_bytes(123,"Linux")==125952
    for raw,system in ((0,"Linux"),(-1,"Darwin"),(True,"Linux"),(1.5,"Linux"),(1,"Windows")):
        try: rss_bytes(raw,system)
        except RuntimeError: pass
        else: raise AssertionError("invalid RSS accepted")
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(name,code,timeout=30):
            p=d/name
            r=measure_render([sys.executable,"-c",code],d,dict(os.environ),p,timeout)
            assert r["peak_rss_scope"]==RSS_SCOPE
            assert type(r["peak_rss_bytes"]) is int and r["peak_rss_bytes"]>0
            assert r["wall_seconds"]>0
            return r,p.read_text()
        r,log=run("success.log","a=bytearray(32*1024*1024); a[::4096]=bytes([7])*8192; print(len(a),flush=True)")
        assert r["status"]=="completed" and r["returncode"]==0
        assert r["peak_rss_bytes"]>=32*1024*1024 and log=="33554432\n"
        r,log=run("failure.log","import sys; print('partial',flush=True); sys.exit(7)")
        assert r["status"]=="runtime_failure" and r["returncode"]==7 and log=="partial\n"
        r,log=run("timeout.log","import time; print('started',flush=True); time.sleep(60)",2)
        assert r["status"]=="timeout" and r["returncode"]<0
        assert log in ("","started\n") # runner scheduling may delay child startup
        try: run("success.log","raise SystemExit(99)")
        except FileExistsError: pass
        else: raise AssertionError("existing log was overwritten")
        assert (d/"success.log").read_text()=="33554432\n"
    print("PASS render process: 2 unit conversions, 5 refusals, success/failure/timeout RSS and log preservation")
if __name__=="__main__": main()
