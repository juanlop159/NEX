"""Independent forward path search for resource-bounded checkpoint cuts."""
import functools,json,pathlib,subprocess,sys,tempfile
from decimal import Decimal
from sd_plan_check import reference
from sd_resume_plan_check import states
ROOT=pathlib.Path(__file__).resolve().parents[1]

def expected(n,nk,start,max_stages,max_mac,max_values):
    work=reference(n,nk)[7+3::8]
    sizes=states(n)
    assert len(work)==len(sizes)==32
    @functools.lru_cache(None)
    def search(i):
        if i==32: return (0,0)
        best=None
        for j in range(i+1,min(32,i+max_stages)+1):
            if sum(work[i:j])>max_mac or sizes[j-1]>max_values: continue
            tail=search(j)
            if tail is not None:
                score=(1+tail[0],sizes[j-1]+tail[1])
                if best is None or score<best: best=score
        return best
    return search(start),work,sizes

def verify(result,args):
    n,nk,start,max_stages,max_mac,max_values=args
    optimum,work,sizes=expected(*args)
    assert result["schema"]=="nex-sd-cut-plan/1"
    assert result["feasible"]==int(optimum is not None)
    records=result["segments"]; assert result["commits"]==len(records)
    if optimum is None:
        assert not records and result["total_snapshot_values"]==result["total_mac_upper"]==0
        return
    assert (len(records),result["total_snapshot_values"])==optimum
    i=start; mac=fields=0
    for j,cost,size in records:
        assert isinstance(j,int) and i<j<=min(32,i+max_stages)
        assert cost==sum(work[i:j])<=max_mac and size==sizes[j-1]<=max_values
        mac+=cost; fields+=size; i=j
    assert i==32 and mac==result["total_mac_upper"]==sum(work[start:])
    assert fields==result["total_snapshot_values"]

def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); cases=[]
    for n in (8,16):
        for start in (0,14,31,32):
            for max_stages in (3,8):
                cases.append((n,77,start,max_stages,100000000000,4194304))
        work=reference(n,77)[10::8]; sizes=states(n)
        cases.extend(((n,77,0,8,max(work),4194304),
                      (n,77,0,8,max(work)-1,4194304),
                      (n,77,0,8,100000000000,min(sizes)),
                      (n,77,0,8,100000000000,1)))
    with tempfile.TemporaryDirectory() as tmp:
        def run(args):
            return subprocess.run([str(exe),"run",str(ROOT/"tools/creator_sd15_cut_plan.nex"),*map(str,args)],
                cwd=tmp,capture_output=True,text=True,timeout=300)
        feasible=0
        for args in cases:
            r=run(args); assert r.returncode==0,(args,r.stderr)
            data=json.loads(r.stdout,parse_float=Decimal); verify(data,args); feasible+=data["feasible"]
            if args[2]==0 and args[3]==8 and args[4]==100000000000 and args[5]==4194304:
                # Equal-length cuts form a feasible baseline. Optimizer cannot be worse.
                assert data["commits"]==4
                assert data["total_snapshot_values"]<=sum(states(args[0])[i-1] for i in (8,16,24,32))
        assert 0<feasible<len(cases)
        for args in ((32,77,0,8,100,100),(8,78,0,8,100,100),
                     (8,77,33,8,100,100),(8,77,0,9,100,100),
                     (8,77,0,8,0,100),(8,77,0,8,100,0)):
            r=run(args); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(args,r.stderr)
        assert not list(pathlib.Path(tmp).iterdir())
    print(f"PASS SD cut schedule: {len(cases)} independent optima/infeasible plans, six refusals")
if __name__=="__main__": main()
