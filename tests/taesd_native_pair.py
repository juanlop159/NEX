#!/usr/bin/env python3
"""Native-only TAESD SIMD A/B, same bytecode and runtime for both routes.

Requires a built host, the standard native bootstrap environment, and the
pinned TAESD checkpoint. PyTorch is used only for the independent oracle.
On x86-64, QEMU results are labeled emulated and not hardware speed evidence.
"""
import argparse
import hashlib
import json
import math
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
from taesd_check import SHA, ROOT, measured
import nexvm_native as nv

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    p.add_argument("--pairs",type=int,default=3)
    p.add_argument("--timeout",type=int,default=900)
    p.add_argument("--correctness-only",action="store_true",help="One run of each route; no speedup statistic")
    a=p.parse_args()
    assert 1<=a.timeout<=1800 and 3<=a.pairs<=10 and not a.report.exists()
    weights=a.weights.resolve()
    assert digest(weights)==SHA
    src=ROOT/"tests"/"image_external"/"taesd_native_pair.nex"
    with tempfile.TemporaryDirectory(prefix="nex-taesd-native-") as tmp:
        work=pathlib.Path(tmp)
        build=work/"build"; build.mkdir()
        nexc,vm=nv.build(build)
        bc=work/"paired.nxb"
        cmd=nv.nexvm_cmd(vm,"self-build",nv.CORE,src,bc)
        r=nv.run(cmd,work,timeout=a.timeout)
        assert r.returncode==0 and bc.is_file(),(r.stdout,r.stderr)
        (work/"taesd_decoder.safetensors").write_bytes(weights.read_bytes())
        refcmd=[sys.executable,str(ROOT/"tests"/"taesd_check.py"),"--weights",str(weights),"--reference"]
        ref,refstats=measured(refcmd,work,a.timeout)
        want=json.loads(ref); assert len(want)==192 and all(map(math.isfinite,want))
        expected=bytes(math.floor(255*max(0,min(1,v))+.5) for v in want)
        reference_values=None
        def run(name):
            nonlocal reference_values
            png=work/"taesd-preview.png"; png.unlink(missing_ok=True)
            cmd=nv.nexvm_cmd(vm,"exec",bc,1 if name=="scalar" else 0)
            out,stats=measured(cmd,work,a.timeout)
            lines=out.splitlines()
            assert lines[-1]=="PASS TAESD native paired decoder",(name,lines[-1:])
            values=list(map(float,lines[:-1]))
            assert len(values)==192 and all(map(math.isfinite,values))
            diff=[x-y for x,y in zip(values,want)]
            assert all(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8) for x,y in zip(values,want)),(name,max(map(abs,diff)))
            assert nv.png_pixels(png.read_bytes())==(8,8,expected),name
            # Stronger within-runtime equality; no tolerance for SIMD vs scalar.
            if reference_values is None: reference_values=values
            else: assert values==reference_values,(name,"scalar/SIMD mismatch")
            return dict(stats,kernel=name,max_abs_error=max(map(abs,diff)),
                        rmse=math.sqrt(math.fsum(d*d for d in diff)/192),png_exact=True)
        warmup=[run("scalar"),run("simd")]
        pairs=[]
        if not a.correctness_only:
            for i in range(a.pairs):
                order=("scalar","simd") if i%2==0 else ("simd","scalar")
                result={name:run(name) for name in order}
                pairs.append({"order":order,"results":result,
                              "scalar_over_simd":result["scalar"]["wall_seconds"]/result["simd"]["wall_seconds"]})
        emulated=bool(nv.bn.EXEC)
        report={"schema":"nex-taesd-native-paired/1",
                "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                "checkpoint_sha256":SHA,"seed_compiler_sha256":digest(nexc),
                "vm_sha256":digest(vm),"bytecode_sha256":digest(bc),
                "platform":platform.platform(),"machine":platform.machine(),
                "launcher":nv.bn.EXEC,"emulated_or_wrapped":emulated,
                "reference":refstats,"scalar_simd_exact":True,"warmup":warmup,"pairs":pairs,
                "median_paired_speedup":statistics.median(r["scalar_over_simd"] for r in pairs) if pairs else None,
                "hardware_speedup_eligible":not emulated and bool(pairs),
                "scope":"same native VM and bytecode, range-backed checkpoint, independent fresh processes; no visual-quality score"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
