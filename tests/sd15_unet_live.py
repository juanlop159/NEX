#!/usr/bin/env python3
"""Preserve diagnostic output even on timeout; exact original-weight numeric gate.
Use a new report and log path. A timeout report is explicitly not a PASS."""
import argparse,hashlib,json,math,pathlib,subprocess,sys,tempfile,time
from taesd_check import ROOT,measured
from sd15_spatial_check import digest,SHA,REV
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights",type=pathlib.Path,required=True); ap.add_argument("--nex",type=pathlib.Path,required=True)
    ap.add_argument("--log",type=pathlib.Path,required=True); ap.add_argument("--report",type=pathlib.Path,required=True)
    ap.add_argument("--case",type=int,choices=(0,1),default=0); ap.add_argument("--timeout",type=int,default=3600)
    a=ap.parse_args(); weights=a.weights.resolve(); exe=a.nex.resolve()
    assert a.timeout>0 and digest(weights)==SHA and not a.report.exists() and not a.log.exists()
    report=dict(schema="nex-sd15-live/1",source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                binary_sha256=digest(exe),checkpoint_sha256=SHA,revision=REV,case=a.case)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); (d/"sd15-unet.safetensors").symlink_to(weights)
        ref,stats=measured([sys.executable,str(ROOT/"tests/sd15_unet_check.py"),"--weights",str(weights),"--reference",str(a.case)],d,a.timeout)
        want=json.loads(ref); assert len(want)==352
        report["reference"]=stats
        start=time.monotonic(); status="incomplete"; rc=None
        with a.log.open("xb") as log:
            child=subprocess.Popen([str(exe),"run",str(ROOT/"tests/image_external/sd15_unet.nex"),str(a.case+2)],cwd=d,stdout=log,stderr=subprocess.STDOUT)
            try:
                rc=child.wait(timeout=a.timeout)
                status="completed" if rc==0 else "runtime_failure"
            except subprocess.TimeoutExpired:
                child.kill(); rc=child.wait(); status="timeout"
            except BaseException:
                child.kill(); child.wait(); raise
        report.update(wall_seconds=time.monotonic()-start,returncode=rc,status=status,log_sha256=digest(a.log))
        lines=a.log.read_text(errors="replace").splitlines()
        records=[]
        for line in lines:
            if not line.startswith("STAGE "): continue
            _,stage,count,elapsed=line.split()
            stage,count,elapsed=int(stage),int(count),float(elapsed)
            assert stage==len(records)+1 and 1<=stage<=32 and count==want[(stage-1)*3]
            assert math.isfinite(elapsed) and elapsed>=0
            records.append(dict(stage=stage,values=count,seconds=elapsed))
        report["stages"]=records
        if status=="completed":
            try:
                assert lines[-1]=="PASS SD15 full small-latent U-Net" and len(records)==32
                got=list(map(float,[s for s in lines[:-1] if not s.startswith("STAGE ")]))
                assert len(got)==352
                for i,(x,y) in enumerate(zip(got,want)):
                    if i<96 and i%3==0: assert x==y,(i,x,y)
                    else: assert math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8),(i,x,y)
                report["status"]="pass"; report["max_abs_epsilon_error"]=max(abs(x-y) for x,y in zip(got[96:],want[96:]))
            except (AssertionError,ValueError) as e:
                report["status"]="parity_failure"; report["error"]=str(e)
    with a.report.open("x") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
    if report["status"]!="pass": raise SystemExit(1)
if __name__=="__main__": main()
