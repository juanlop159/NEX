#!/usr/bin/env python3
"""Full native ARM64 learned trajectory on physical Apple Silicon."""
import argparse
import hashlib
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
from cifar_sample_check import N,TIMES,noise_bytes
from taesd_check import ROOT,measured
import nexvm_native as nv

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--timeout",type=int,default=3600)
    a=p.parse_args(); path=a.weights.resolve()
    assert platform.system()=="Darwin" and platform.machine()=="arm64" and not nv.bn.EXEC, "physical Apple Silicon required; use the 8x8 correctness gate under QEMU"
    assert 1<=a.timeout<=3600 and digest(path)==SHA and not a.report.exists()
    image_path=a.report.with_name("cifar-native-sample.png")
    assert not image_path.exists()
    raw=noise_bytes()
    source=ROOT/"tests"/"image_external"/"cifar_sample.nex"
    with tempfile.TemporaryDirectory(prefix="nex-cifar-native-sample-") as tmp:
        work=pathlib.Path(tmp)
        shutil.copyfile(path,work/"ddpm-cifar10.safetensors")
        cfg=work/"config.json"; cfg.write_text(json.dumps(config()))
        noise=work/"cifar-noise.bin"; noise.write_bytes(raw)
        ref,refstats=measured([sys.executable,str(ROOT/"tests"/"cifar_sample_check.py"),"--weights",str(path),"--config",str(cfg),"--noise",str(noise),"--reference"],work,a.timeout)
        want=json.loads(ref)
        assert len(want)==4*N and all(map(math.isfinite,want))
        build=work/"build"; build.mkdir()
        start=time.monotonic(); nexc,vm=nv.build(build); bootstrap_seconds=time.monotonic()-start
        bc=work/"cifar-sample.nxb"
        _,compile_stats=measured(nv.nexvm_cmd(vm,"self-build",nv.CORE,source,bc),work,a.timeout)
        assert bc.is_file() and bc.stat().st_size>0
        out,stats=measured(nv.nexvm_cmd(vm,"exec",bc),work,a.timeout)
        lines=out.splitlines(); assert lines[-1]=="PASS CIFAR10 four-step sample"
        got=list(map(float,lines[:-1])); assert len(got)==len(want) and all(map(math.isfinite,got))
        diff=[x-y for x,y in zip(got,want)]
        assert all(math.isclose(x,y,abs_tol=1e-9,rel_tol=1e-8) for x,y in zip(got,want)),max(map(abs,diff))
        expected=bytes(math.floor(127.5*(1+max(-1,min(1,x)))+.5) for x in want[-N:])
        png=(work/"cifar-sample.png").read_bytes()
        assert nv.png_pixels(png)==(32,32,expected),"native sample RGB differs"
        report={"schema":"nex-cifar-native-sample/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                "checkpoint_revision":REV,"checkpoint_sha256":SHA,"seed_compiler_sha256":digest(nexc),"vm_sha256":digest(vm),
                "core_sha256":digest(nv.CORE),"bytecode_sha256":digest(bc),"noise_sha256":hashlib.sha256(raw).hexdigest(),
                "png_sha256":hashlib.sha256(png).hexdigest(),"rgb_sha256":hashlib.sha256(expected).hexdigest(),
                "platform":platform.platform(),"machine":platform.machine(),"launcher":nv.bn.EXEC,"emulated_or_wrapped":False,
                "bootstrap_seconds":bootstrap_seconds,"self_build":compile_stats,"reference":refstats,"native_exec":stats,
                "timesteps":TIMES,"sample_values":len(got),"rgb_channels":N,"png_exact":True,
                "max_abs_error_by_step":[max(map(abs,diff[i*N:(i+1)*N])) for i in range(4)],
                "rmse_by_step":[math.sqrt(math.fsum(v*v for v in diff[i*N:(i+1)*N])/N) for i in range(4)],
                "scope":"native ARM64 self-built bytecode, four-step unconditional learned sample, single fresh process; no Go or PyTorch in the measured native execution, no throughput or visual-quality claim"}
        with image_path.open("xb") as f: f.write(png)
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
