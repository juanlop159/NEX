#!/usr/bin/env python3
"""Optional real-checkpoint decoder conformance + isolated process benchmarks.
No model download unless --download is supplied. PyTorch is oracle-only.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT=pathlib.Path(__file__).resolve().parents[1]
REV="614f76814bbe30edbe2e627ace1c2234c81a2c0e"
SHA="f0fb51dd10d41c26612c070fa0b52ea0215a5ff90792134b4971109dd713c019"
URL=f"https://huggingface.co/madebyollin/taesd/resolve/{REV}/taesd_decoder.safetensors"

def reference(weights,latent_size=1,latent_override=None,return_values=False):
    import torch
    from safetensors.torch import load_file
    from torch.nn import functional as F
    torch.set_num_threads(1)
    p=load_file(str(weights),device="cpu")
    assert len(p)==67
    p={k:v.to(torch.float64) for k,v in p.items()}
    def conv(x,key):
        return F.conv2d(x,p[key+".weight"],p.get(key+".bias"),padding=1)
    def block(x,key):
        a=F.relu(conv(x,key+".conv.0"))
        a=F.relu(conv(a,key+".conv.2"))
        return F.relu(x+conv(a,key+".conv.4"))
    if latent_override is not None:
        assert len(latent_override)==latent_size*latent_size*4
        x=torch.tensor(latent_override,dtype=torch.float64).reshape(1,latent_size,latent_size,4).permute(0,3,1,2).contiguous()
    elif latent_size==1:
        x=torch.tensor([.25,-.5,1.,-1.5],dtype=torch.float64).reshape(1,4,1,1)
    else:
        n=latent_size
        x=torch.tensor([((i*13+7)%41-20)/16 for i in range(n*n*4)],dtype=torch.float64).reshape(1,n,n,4).permute(0,3,1,2).contiguous()
    with torch.inference_mode():
        x=F.relu(conv(3*torch.tanh(x/3),"1"))
        for start in (3,8,13):
            if start!=3:
                x=F.interpolate(x,scale_factor=2,mode="nearest")
                x=conv(x,str(start-1))
            for i in range(start,start+3):
                x=block(x,str(i))
        x=conv(F.interpolate(x,scale_factor=2,mode="nearest"),"17")
        x=conv(block(x,"18"),"19")
    assert tuple(x.shape)==(1,3,latent_size*8,latent_size*8)
    values=x.permute(0,2,3,1).reshape(-1).tolist()
    if return_values: return values
    print(json.dumps(values))

def measured(cmd,cwd,timeout):
    # wait4 yields per-child max RSS (not the cumulative RUSAGE_CHILDREN peak).
    # Linux reports KiB, macOS bytes. Each invocation is a fresh process.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start=time.monotonic()
        p=subprocess.Popen(cmd,cwd=cwd,stdout=out,stderr=err,
                           env=dict(os.environ,NEX_NO_UPDATE="1"))
        while True:
            pid,status,usage=os.wait4(p.pid,os.WNOHANG)
            if pid:
                p.returncode=os.waitstatus_to_exitcode(status)
                break
            if time.monotonic()-start>timeout:
                p.kill()
                _,status,usage=os.wait4(p.pid,0)
                p.returncode=os.waitstatus_to_exitcode(status)
                raise TimeoutError(f"command timed out after {timeout}s: {cmd}")
            time.sleep(.01)
        elapsed=time.monotonic()-start
        out.seek(0); err.seek(0)
        stdout=out.read().decode(); stderr=err.read().decode()
        if p.returncode:
            raise RuntimeError(f"{cmd}: exit {p.returncode}\n{stdout}\n{stderr}")
        rss=usage.ru_maxrss*(1 if platform.system()=="Darwin" else 1024)
        return stdout,{"wall_seconds":elapsed,"peak_rss_bytes":rss}

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    parser=argparse.ArgumentParser()
    parser.add_argument("--weights",type=pathlib.Path,required=True)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--nex",type=pathlib.Path)
    parser.add_argument("--mode",choices=("run","interpret"),default="run")
    parser.add_argument("--storage",choices=("whole","range","cache"),default="whole")
    parser.add_argument("--latent-size",type=int,choices=(1,2,4,8,16),default=1)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--timeout",type=int,default=1800)
    parser.add_argument("--report",type=pathlib.Path)
    parser.add_argument("--reference",action="store_true",help=argparse.SUPPRESS)
    a=parser.parse_args()
    path=a.weights.resolve()
    if not path.exists() and a.download:
        # Bounded download; do not overwrite an existing file.
        with urllib.request.urlopen(URL,timeout=60) as r:
            data=r.read(16*1024*1024+1)
        assert len(data)<=16*1024*1024 and hashlib.sha256(data).hexdigest()==SHA
        with path.open("xb") as f: f.write(data)
    raw=path.read_bytes(); assert hashlib.sha256(raw).hexdigest()==SHA,"unexpected checkpoint digest"
    if a.reference:
        reference(path,a.latent_size); return
    assert a.nex and 1<=a.repeats<=10 and a.timeout>0
    assert a.latent_size==1 or a.storage=="range","larger latents use range-backed decoder"
    exe=a.nex.resolve()
    assert exe.is_file()
    if a.report:
        assert not a.report.exists(),"report already exists"
    src=ROOT/"tests"/"image_external"/({"whole":"taesd_decode.nex","range":"taesd_range_decode.nex","cache":"taesd_cache_decode.nex"}[a.storage])
    with tempfile.TemporaryDirectory(prefix="nex-taesd-") as tmp:
        work=pathlib.Path(tmp); (work/"taesd_decoder.safetensors").write_bytes(raw)
        refcmd=[sys.executable,str(pathlib.Path(__file__).resolve()),"--weights",str(path),"--reference","--latent-size",str(a.latent_size)]
        nexcmd=[str(exe),a.mode,str(src)]
        if a.latent_size!=1:
            nexcmd=[str(exe),a.mode,str(ROOT/"tests"/"image_external"/"taesd_large_decode.nex"),str(a.latent_size)]
        samples={"torch_reference":[],"nex":[]}
        results=[]
        for _ in range(a.repeats):
            ref,stats=measured(refcmd,work,a.timeout); samples["torch_reference"].append(stats)
            actual,stats=measured(nexcmd,work,a.timeout); samples["nex"].append(stats)
            want=json.loads(ref); lines=actual.splitlines()
            assert lines[-1]=="PASS TAESD decoder"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==192*a.latent_size*a.latent_size
            assert all(math.isfinite(v) for v in got+want)
            diff=[a-b for a,b in zip(got,want)]
            maxerr=max(map(abs,diff)); rmse=math.sqrt(math.fsum(d*d for d in diff)/len(diff))
            # f64 scalar vs f64 convolution backend: explicit per-element gate.
            assert all(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8) for a,b in zip(got,want)),(maxerr,rmse)
            from nexvm_native import png_pixels
            w,h,pixels=png_pixels((work/"taesd-preview.png").read_bytes())
            expected=bytes(math.floor(255*max(0,min(1,v))+.5) for v in want)
            assert (w,h,pixels)==(8*a.latent_size,8*a.latent_size,expected),"preview pixels differ"
            results.append({"max_abs_error":maxerr,"rmse":rmse,"rgb_channels":len(got),"png_exact":True})
        summary={k:{"median_wall_seconds":statistics.median(v["wall_seconds"] for v in s),
                    "max_peak_rss_bytes":max(v["peak_rss_bytes"] for v in s),"runs":s} for k,s in samples.items()}
    report={"checkpoint_revision":REV,"checkpoint_sha256":SHA,"license":"MIT",
            "source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "nex_binary_sha256":hashlib.sha256(exe.read_bytes()).hexdigest(),
            "platform":platform.platform(),"machine":platform.machine(),"mode":a.mode,"storage":a.storage,"decodes_per_nex_process":2 if a.storage=="cache" else 1,
            "input_shape_hwc":[a.latent_size,a.latent_size,4],"reference_dtype":"float64","reference_threads":1,
            "measurements":summary,"correctness":results,
            "scope":"cold process wall time and peak RSS including load and initialization; no visual quality score"}
    output=json.dumps(report,indent=2)+"\n"
    if a.report:
        with a.report.open("x") as f: f.write(output)
    print(output,end="")

if __name__=="__main__": main()
