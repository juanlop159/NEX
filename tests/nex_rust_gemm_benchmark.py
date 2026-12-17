"""Equal-input, independent-oracle, process-wall CPU comparison against Rust."""
import argparse,hashlib,json,math,os,platform,shutil,statistics,subprocess,tempfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SHAPES=((16,128,32),(32,768,128),(32,2560,128),(64,1024,256))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def execute(cmd):
    start=time.perf_counter()
    p=subprocess.run(cmd,capture_output=True,text=True,env=dict(os.environ,NEX_NO_UPDATE='1',GOMAXPROCS='1'),timeout=120)
    elapsed=time.perf_counter()-start
    if p.returncode:raise RuntimeError(p.stderr)
    lines=p.stdout.splitlines()
    assert len(lines)==3 and lines[0]=='NEX-CPU-GEMM/1' and lines[-1]=='END NEX-CPU-GEMM/1'
    got=[float(x) for x in lines[1][1:-1].split()]
    assert all(math.isfinite(x) for x in got)
    return got,elapsed
def oracle(shape,exact):
    m,k,n=shape;da,db=(8,16) if exact else (7,19)
    a=[((i*13)%31-15)/da for i in range(m*k)]
    b=[((i*17)%37-18)/db for i in range(k*n)]
    return [math.fsum(a[i*k+t]*b[t*n+j] for t in range(k)) for i in range(m) for j in range(n)]
def parity(got,want,exact):
    assert len(got)==len(want)
    err=max(abs(x-y) for x,y in zip(got,want))
    assert err<=(0 if exact else 1e-10),err
    return err
def main():
    if not __debug__:raise SystemExit('assertions required')
    p=argparse.ArgumentParser();p.add_argument('nex',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--trials',type=int,default=5);p.add_argument('--nex-only',action='store_true',help='diagnostic only, no cross-language ratio');a=p.parse_args()
    assert 3<=a.trials<=15 and not a.out.exists()
    nex=a.nex.resolve(strict=True);source=ROOT/'tests/rust/gemm.rs';entry=ROOT/'tools/creator_cpu_gemm_check.nex'
    rustc=shutil.which('rustc') if not a.nex_only else None
    if not a.nex_only and rustc is None:raise SystemExit('rustc required for comparison; --nex-only reports diagnostic only')
    report=dict(schema='nex-rust-cpu-gemm/1',scope='process wall time including startup, allocation, input construction and text output; not isolated kernel or generative performance',platform=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),thread_policy='GOMAXPROCS=1; single-thread Rust loop',nex_version=subprocess.check_output([str(nex),'version'],text=True,env=dict(os.environ,NEX_NO_UPDATE='1')).strip(),nex_sha256=digest(nex),nex_entry_sha256=digest(entry),tensor_source_sha256=digest(ROOT/'lib/tensor.nex'),rust_source_sha256=digest(source),rust_version=None,rust_flags=['-C','opt-level=3','-C','target-cpu=native'],cases=[])
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'rust-gemm'
        if rustc:
            report['rust_version']=subprocess.check_output([rustc,'-Vv'],text=True).strip()
            subprocess.run([rustc,str(source),*report['rust_flags'],'-o',str(exe)],check=True,timeout=120)
            report['rust_binary_sha256']=digest(exe)
        # Exact and nondyadic checks precede any timing. Full matrix oracle
        # uses math.fsum independently; all timed trials are revalidated.
        for shape in SHAPES:
            for exact in (0,1):
                want=oracle(shape,exact);args=list(map(str,(*shape,exact)))
                commands={'nex':[str(nex),'run',str(entry),'2',*args]}
                if rustc:commands['rust']=[str(exe),*args]
                times={name:[] for name in commands};errors={name:0. for name in commands}
                for name,cmd in commands.items():
                    got,_=execute(cmd);errors[name]=parity(got,want,exact)
                for trial in range(a.trials):
                    names=list(commands)
                    if trial%2:names.reverse()
                    for name in names:
                        got,elapsed=execute(commands[name]);errors[name]=max(errors[name],parity(got,want,exact));times[name].append(elapsed)
                med={name:statistics.median(t) for name,t in times.items()}
                row=dict(shape=shape,exact=bool(exact),macs=math.prod(shape),seconds=times,median_seconds=med,max_abs_error=errors,rust_over_nex=None if not rustc else med['rust']/med['nex'])
                report['cases'].append(row);print(json.dumps(row),flush=True)
    with a.out.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
if __name__=='__main__':main()
