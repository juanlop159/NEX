"""Atomic, incremental QA report; incomplete runs never imply conformance."""
import json
import os
import pathlib
import tempfile

PHASES=("host_run","host_interpret","hosted_process_oracles","native_build_and_image")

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
    """Require ordered phase results and exact coverage of each selected oracle."""
    deny=(False,False)
    if (not isinstance(report,dict) or report.get("state")!="finished"
            or report.get("active_phase") is not None or report.get("active_oracle") is not None):
        return deny
    phases=report.get("phases")
    native=report.get("native_requested")
    if (type(native) is not bool or not isinstance(phases,list) or not isinstance(expected,dict)
            or tuple(expected)!=PHASES or len(phases)!=len(expected)):
        return deny
    completed=[]
    for i,(name,oracles) in enumerate(expected.items()):
        phase=phases[i]
        selected=native or name!="native_build_and_image"
        if (not isinstance(phase,dict) or phase.get("name")!=name or "failed_oracle" in phase
                or phase.get("status")!=("pass" if selected else "not_run")):
            return deny
        if selected:
            if not oracles or len(set(oracles))!=len(oracles):
                return deny
            completed.extend({"phase":name,"oracle":oracle} for oracle in oracles)
    good=(report.get("completed_oracles")==completed and
          report.get("source_unchanged") is True and
          report.get("host_binary_unchanged") is True)
    return good,good and native
