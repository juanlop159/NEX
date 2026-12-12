#!/usr/bin/env python3
"""Focused IMAGE verification with provenance, independent of the full CI queue.

Run from a checked-out revision after sh build.sh:
  python3 tests/image_qa.py --build-native --require-clean --report /tmp/nex-image-qa.json

A report is evidence of the selected tests, not of the whole compiler or
frontier image quality. This script never edits source, goldens or git refs.
"""
import argparse
import contextlib
import datetime
import hashlib
import io
import json
import os
import pathlib
import platform
import subprocess
import sys
import tempfile
import time
import traceback
from qa_progress import PHASES,publish,verdict

ROOT=pathlib.Path(__file__).resolve().parents[1]

def oracle_plan():
    """Use the same ordered registries as the runners, including one-off gates."""
    import image_native_check as image
    import image_hosted_check as hosted
    common=("image_foundation_and_pixels", *(m.__name__ for m in image.CHECKS))
    return {
        "host_run": common,
        "host_interpret": common,
        "hosted_process_oracles": ("hosted_registration", *hosted.ORACLES, *hosted.ADDITIONAL_ORACLES),
        "native_build_and_image": ("native_bootstrap", "native_simd", "native_range_io", *common),
    }

def git(*args):
    r=subprocess.run(["git","-C",str(ROOT),*args],capture_output=True,text=True,check=True,timeout=30)
    return r.stdout.strip()

def snapshot():
    return {"commit":git("rev-parse","HEAD"),
            "tracked_changes":git("status","--porcelain","--untracked-files=no")}

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):
            h.update(b)
    return h.hexdigest()

def run_phase(label,fn):
    start=time.monotonic()
    buf=io.StringIO()
    status="pass"
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            fn()
        except Exception:
            status="fail"
            traceback.print_exc()
    log=buf.getvalue()
    print(f"{label}: {status}",file=sys.stderr)
    return {"name":label,"status":status,"elapsed_seconds":round(time.monotonic()-start,3),"log":log}

def main():
    if not __debug__:
        raise SystemExit("QA requires Python assertions enabled; do not use -O")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host",type=pathlib.Path,help="Hosted executable built from this checkout")
    p.add_argument("--build-native",action="store_true",help="Build the native VM via the existing self-host bootstrap")
    p.add_argument("--require-clean",action="store_true",help="Refuse a checkout with tracked changes")
    p.add_argument("--report",type=pathlib.Path,help="Write a new JSON report outside the checkout")
    args=p.parse_args()
    report_path=None
    if args.report:
        report_path=args.report.resolve()
        if ROOT==report_path or ROOT in report_path.parents:
            p.error("report must be outside the checkout")
        if report_path.exists():
            p.error("report already exists; use a new path")
    before=snapshot()
    if args.require_clean and before["tracked_changes"]:
        p.error("tracked worktree is dirty")
    os.environ["NEX_NO_UPDATE"]="1"
    if args.host is not None:
        os.environ["NEX"]=str(args.host.resolve())
    import nexvm_native as nv
    import image_native_check as image
    plan=oracle_plan()
    assert tuple(plan)==PHASES
    host=pathlib.Path(nv.bn.NEX).resolve()
    if not host.is_file():
        p.error(f"host executable missing: {host}; build from this checkout first")
    os.environ["NEX"]=str(host)
    nv.bn.NEX=str(host)
    version=subprocess.run([str(host),"version"],capture_output=True,text=True,check=True,timeout=30).stdout.strip()
    report={"schema":"nex-image-qa/2","state":"running","active_phase":None,"active_oracle":None,"completed_oracles":[],
            "selected_tests_pass":False,"all_three_paths_pass":False,"started_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source":before,"platform":{"system":platform.system(),"machine":platform.machine(),"release":platform.release()},
            "host":{"path":str(host),"sha256":sha256(host),"version":version},
            "native_requested":args.build_native,"native":None,"phases":[]}
    if report_path: publish(report_path,report,first=True)
    def save():
        if report_path: publish(report_path,report)
    def progress(name,done):
        assert report["active_phase"] in PHASES
        if done:
            assert report["active_oracle"]==name
            report["completed_oracles"].append({"phase":report["active_phase"],"oracle":name})
            report["active_oracle"]=None
        else:
            assert report["active_oracle"] is None
            report["active_oracle"]=name
        save()
    def phase(label,fn):
        report["active_phase"]=label
        save()
        def checked():
            fn()
            actual=tuple(e["oracle"] for e in report["completed_oracles"] if e["phase"]==label)
            assert actual==plan[label], ("incomplete or out-of-order oracle coverage",label,actual,plan[label])
        outcome=run_phase(label,checked)
        if report["active_oracle"] is not None:
            assert outcome["status"]=="fail"
            outcome["failed_oracle"]=report["active_oracle"]
            report["active_oracle"]=None
        report["phases"].append(outcome)
        report["active_phase"]=None
        save()
    for mode in ("run","interpret"):
        phase("host_"+mode,lambda mode=mode:image.check([str(host),mode],nv.png_pixels,progress=progress))
    def hosted():
        import image_hosted_check
        programs=[str(p.relative_to(ROOT)) for d in ("tests","examples") for p in (ROOT/d).glob("*.nex")]
        progress("hosted_registration",False)
        image_hosted_check.check_registration(image.PROGRAMS,programs)
        progress("hosted_registration",True)
        image_hosted_check.check(host,progress=progress)
    phase("hosted_process_oracles",hosted)
    if args.build_native:
        with tempfile.TemporaryDirectory(prefix="nex-image-qa-") as tmp:
            def native():
                work=pathlib.Path(os.path.realpath(tmp))
                progress("native_bootstrap",False)
                nexc,vm=nv.build(work)
                report["native"]={"sha256":sha256(vm),"bytes":vm.stat().st_size,
                                  "target":nv.bn.HOST_TARGET,"launcher":nv.bn.EXEC}
                # Run the actual seed-level SIMD and sparse range tests too;
                # the full-language suite alone cannot certify raw bounds traps.
                progress("native_bootstrap",True)
                progress("native_simd",False)
                nv.bn.check_simd(nexc,work)
                progress("native_simd",True)
                import range_io_check
                progress("native_range_io",False)
                range_io_check.check(nv.bn,nexc,work)
                progress("native_range_io",True)
                image.check(nv.nexvm_cmd(vm,"run",nv.CORE),nv.png_pixels,progress=progress)
            phase("native_build_and_image",native)
    else:
        report["phases"].append({"name":"native_build_and_image","status":"not_run","log":"Use --build-native to verify native execution."})
    after=snapshot()
    report["source_after"]=after
    report["source_unchanged"]=before==after
    report["host_binary_unchanged"]=report["host"]["sha256"]==sha256(host)
    report["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    report["state"]="finished"
    report["selected_tests_pass"],report["all_three_paths_pass"]=verdict(report,plan)
    save()
    result=json.dumps(report,indent=2,sort_keys=True)+"\n"
    print(result,end="")
    return 0 if report["selected_tests_pass"] else 1

if __name__=="__main__":
    sys.exit(main())
