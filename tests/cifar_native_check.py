#!/usr/bin/env python3
"""Real-weight native ARM64 U-Net gate. No Go host in measured inference."""
import argparse
import json
import math
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from cifar_full_check import config
from cifar_stem_check import SHA,REV,digest
from taesd_check import ROOT,measured
import nexvm_native as nv

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--size",type=int,choices=(8,32),default=8)
    p.add_argument("--timeout",type=int,default=1800)
    a=p.parse_args(); path=a.weights.resolve()
    assert 1<=a.timeout<=3600 and digest(path)==SHA and not a.report.exists()
    n=a.size; src=ROOT/"tests"/"image_external"/"cifar_full.nex"
    with tempfile.TemporaryDirectory(prefix="nex-cifar-native-") as tmp:
        work=pathlib.Path(tmp); shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        cfg=work/"config.json"; cfg.write_text(json.dumps(config()))
        ref,refstats=measured([sys.executable,str(ROOT/"tests"/"cifar_full_check.py"),"--weights",str(path),"--config",str(cfg),"--reference",str(n)],work,a.timeout)
        want=json.loads(ref); assert len(want)==36+n*n*3 and all(map(math.isfinite,want))
        build=work/"build"; build.mkdir()
        start=time.monotonic(); nexc,vm=nv.build(build); bootstrap_seconds=time.monotonic()-start
        bc=work/"cifar-full.nxb"
        _,compile_stats=measured(nv.nexvm_cmd(vm,"self-build",nv.CORE,src,bc),work,a.timeout)
        assert bc.is_file() and bc.stat().st_size>0
        runs=[]; first=None
        for mode,args in (("run",("run",nv.CORE,src,n)),("exec",("exec",bc,n))):
            out,stats=measured(nv.nexvm_cmd(vm,*args),work,a.timeout)
            lines=out.splitlines(); assert lines[-1]=="PASS CIFAR10 full U-Net epsilon",(mode,lines[-1:])
            got=list(map(float,lines[:-1])); assert len(got)==len(want) and all(map(math.isfinite,got))
            assert got[:36:3]==want[:36:3],(mode,"block shapes")
            if first is None: first=got
            else: assert got==first,(mode,"native run/exec mismatch")
            diff=[x-y for x,y in zip(got,want)]
            assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),(mode,max(map(abs,diff)))
            runs.append(dict(stats,mode=mode,epsilon_values=n*n*3,trace_values=36,
                             trace_max_abs_error=max(map(abs,diff[:36])),max_abs_error=max(map(abs,diff[36:])),
                             rmse=math.sqrt(math.fsum(d*d for d in diff[36:])/(n*n*3))))
        report={"schema":"nex-cifar-native/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                "checkpoint_revision":REV,"checkpoint_sha256":SHA,"seed_compiler_sha256":digest(nexc),
                "vm_sha256":digest(vm),"core_sha256":digest(nv.CORE),"bytecode_sha256":digest(bc),
                "platform":platform.platform(),"machine":platform.machine(),"launcher":nv.bn.EXEC,
                "emulated_or_wrapped":bool(nv.bn.EXEC),"size":n,"bootstrap_seconds":bootstrap_seconds,
                "self_build":compile_stats,"reference":refstats,"native_run_exec_exact":True,"runs":runs,
                "scope":"native ARM64 full epsilon predictor with original checkpoint; native run includes self compilation, exec uses self-built bytecode; QEMU RSS and time are not hardware benchmarks"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
