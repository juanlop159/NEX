"""Atomic, incremental QA report; incomplete runs never imply conformance."""
import json
import os
import pathlib
import tempfile

def publish(path, report, first=False):
    path=pathlib.Path(path)
    # Same-directory temporary file ensures atomic visibility. The first
    # publication uses a hard link to refuse any pre-existing destination.
    fd,tmp=tempfile.mkstemp(prefix="."+path.name+".",dir=path.parent)
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as f:
            json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        if first:
            os.link(tmp,path)
        else:
            os.replace(tmp,path)
        dfd=os.open(path.parent,os.O_RDONLY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def verdict(report,expected):
    # Do not certify a prefix, duplicated phase, wrong order, or missing
    # terminal identity check. A hosted-only result remains selected-only.
    if report.get("state")!="finished" or report.get("active_phase") is not None or report.get("active_oracle") is not None:
        return False,False
    phases=report["phases"]
    if [p["name"] for p in phases]!=list(expected):
        return False,False
    statuses=[p["status"] for p in phases]
    native=report["native_requested"]
    if type(native) is not bool or not statuses:
        return False,False
    if statuses[-1]!=("pass" if native else "not_run"):
        return False,False
    good=(all(s=="pass" for s in statuses[:-1]) and
          report.get("source_unchanged") is True and
          report.get("host_binary_unchanged") is True)
    return good,good and native
