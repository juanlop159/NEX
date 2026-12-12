"""Independent exhaustive topological-order oracle for activation lifetimes."""
import itertools
import pathlib
import subprocess
import sys
import tempfile

def graph(f):
    n=6
    if f==0: return [16,13,14,1,14,13],[7,6,2,3,1,6],[0,0,0,0,0,1],[set(),{0},set(),{1},{0,1,2,3},set()]
    return ([(1+(i*7+f*11)%20) for i in range(n)],[(i*3+f)%8 for i in range(n)],
            [int(i==n-1 or (f%3==0 and i==0)) for i in range(n)],
            [{j for j in range(i) if (i*13+j*7+f*5)%7<2} for i in range(n)])
def simulate(g,order):
    sizes,scratch,pin,deps=g
    positions={node:i for i,node in enumerate(order)}
    assert len(positions)==len(sizes)
    for node,parents in enumerate(deps):
        assert all(positions[p]<positions[node] for p in parents)
    # Compute intervals from last consumer position, not a completed-subset scan.
    last=[len(order) if pin[i] else max([positions[j] for j,p in enumerate(deps) if i in p]+[positions[i]]) for i in range(len(order))]
    trace=[]
    for t,i in enumerate(order):
        before=sum(sizes[j] for j in range(len(order)) if positions[j]<t<=last[j])
        after=sum(sizes[j] for j in range(len(order)) if positions[j]<=t<last[j])
        trace.extend((before,before+sizes[i]+scratch[i],after))
    return max(trace[1::3]),trace
def optimum(g):
    return min(simulate(g,p)[0] for p in itertools.permutations(range(6)) if all(p.index(j)<p.index(i) for i,parents in enumerate(g[3]) for j in parents))
def check_values(g,raw,method):
    peak,fits,optimal=raw[:3]; order=list(map(int,raw[3:9]))
    assert raw[3:9]==order and sorted(order)==list(range(6))
    expected,trace=simulate(g,order)
    assert peak==expected and raw[9:]==trace and fits==int(peak<=59) and optimal==1-method
    if method==0: assert peak==optimum(g)
    return peak
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("activation_plan.nex").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS activation lifetime planner"
            got=list(map(float,lines[:-1])); assert len(got)==17*54
            for f in range(17):
                g=graph(f); a=check_values(g,got[f*54:f*54+27],0); b=check_values(g,got[f*54+27:f*54+54],1)
                assert a<=b
                if f==0: assert (a,b)==(59,72)
            for n in range(1,9):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS activation planner: 17 exhaustive DAG optima, 34 lifetime traces, eight refusals")
if __name__=="__main__": main()
