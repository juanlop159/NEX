"""Compare valid-prefix Qwen against full padded baseline and dense oracle."""
import argparse,json,math,os,subprocess,tempfile,time
from pathlib import Path
from qwen_context_check import fixture,pack,near
from qwen_context_oracle import context
ROOT=Path(__file__).resolve().parents[1]

def work(g,n,valid,depth):
    d,kv,hd=g[1],g[3],g[4]
    assert 1<=valid<=n
    old=2*depth*n*d*kv*hd
    new=2*depth*valid*d*kv*hd
    return old,new

def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=Path)
    p.add_argument("--route",choices=("run","interpret"));p.add_argument("--vision",action="store_true");p.add_argument("--cpu-gemm",action="store_true",help="exercise standard-runtime backend 2")
    p.add_argument("--quick",action="store_true",help="three diagnostic cases; full CI remains the default")
    p.add_argument("--case",nargs=2,type=int,action="append",metavar=("VALID","TILE"),
                   help="repeat to select exact cases on a time-limited executor")
    a=p.parse_args();exe=a.nex.resolve(strict=True)
    full=tuple((valid,tile) for valid in (1,2,3,4,5) for tile in (1,2,5))
    if a.case:
        cases=tuple(map(tuple,a.case))
        if a.quick or len(set(cases))!=len(cases) or any(x not in full for x in cases):
            p.error("--case must select distinct full-matrix cases and cannot combine with --quick")
    else:cases=((1,5),(3,2),(5,1)) if a.quick else full
    job,dims,w=fixture();names=list(dims)
    with tempfile.TemporaryDirectory() as tmp:
        cwd=Path(tmp);f0=cwd/"qwen-0.safetensors";f1=cwd/"qwen-1.safetensors"
        pack(f0,names[::2],dims,w);pack(f1,names[1::2],dims,w)
        frozen=(f0.read_bytes(),f1.read_bytes())
        for route in ((a.route,) if a.route else ("run","interpret")):
            components=0;error=0.;baseline={};cpu_delta=0.
            for backend in ((0,1,2) if a.vision and a.cpu_gemm else (0,1) if a.vision else (0,2) if a.cpu_gemm else (0,)):
                for valid,tile in cases:
                    obj=dict(job,valid=valid,opts=[tile,3,4,backend],
                             ids=[1,4,8,9,13],positions=[2,5,9,10,17])
                    (cwd/"qwen-context.json").write_text(json.dumps(obj))
                    want=context(obj,w);out=[];elapsed=[]
                    for mode in (0,2):
                        start=time.monotonic()
                        q=subprocess.run([str(exe),route,str(ROOT/"tools/creator_qwen_context.nex"),
                                          str(mode),str(backend)],cwd=cwd,capture_output=True,
                                         env=dict(os.environ,NEX_NO_UPDATE="1"),timeout=180)
                        elapsed.append(time.monotonic()-start)
                        assert q.returncode==0,q.stderr
                        lines=q.stdout.decode().strip().splitlines()
                        assert lines[0]=="NEX-QWEN-CONTEXT/1" and lines[-1]=="END NEX-QWEN-CONTEXT/1"
                        rows=[]
                        for line in lines[1:-1]:
                            z=[float(x) for x in line[1:-1].replace(","," ").split()]
                            assert len(z)%18==0
                            rows.extend(z[i:i+18] for i in range(0,len(z),18))
                        assert len(rows)==5;error=max(error,near(rows,want));components+=sum(map(len,rows))
                        out.append((q.stdout,rows))
                    if backend==0:
                        assert out[0][0]==out[1][0],"scalar prefix changes context bits"
                        baseline[(valid,tile)]=out[0][1]
                    else:
                        near(out[0][1],out[1][1])
                        if backend==2:
                            for _,rows in out:cpu_delta=max(cpu_delta,near(rows,baseline[(valid,tile)]))
                    print(route,backend,valid,tile,elapsed,flush=True)
                assert (f0.read_bytes(),f1.read_bytes())==frozen
            print(route,"components",components,"max absolute error",error,"CPU versus scalar",cpu_delta,flush=True)
    old,new=work([151936,2560,32,8,128,9728,36],512,64,27)
    print("Qwen K/V projection MACs only",old,new,"removed",old-new)
    print("PASS prefix context and all padded query outputs")
if __name__=="__main__":main()
