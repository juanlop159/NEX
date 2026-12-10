"""Independent graph execution and last-consumer lifetime oracle."""
import itertools
import pathlib
import subprocess
import sys
import tempfile
from activation_plan_check import simulate

G=([64]*7,[0]*7,[0,0,0,0,0,1,1],[set(),set(),{0,1},{0,1},{2},{3,4},set()])
REORDER=([64]*7,[0]*7,[1,0,0,0,0,0,1],[set(),set(),set(),{1,2},{1,2},{3},{4,5}])
def expected():
    values=[]
    for i in range(8):
        a=.25+i*.125; b=-.5+i*.25
        values.extend((2*(a+b)-1+a*b,.375-i*.125))
    return values
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("tensor_graph.nex").resolve()
    best=min(simulate(G,p)[0] for p in itertools.permutations(range(7)) if all(p.index(j)<p.index(i) for i,parents in enumerate(G[3]) for j in parents))
    baseline=simulate(G,tuple(range(7)))[0]
    better=min(simulate(REORDER,p)[0] for p in itertools.permutations(range(7)) if all(p.index(j)<p.index(i) for i,parents in enumerate(REORDER[3]) for j in parents))
    natural=simulate(REORDER,tuple(range(7)))[0]
    assert (better,natural)==(256,320)
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS executable bounded tensor graph"
            got=list(map(float,lines[:-1])); assert len(got)==46
            order=list(map(int,got[2:9])); assert sorted(order)==list(range(7)) and order==got[2:9]
            peak,trace=simulate(G,order)
            assert got[:2]==[best,baseline] and peak==best and got[9:30]==trace and got[30:]==expected()
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=run(7); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS reordered tensor graph budget"
            got=list(map(float,lines[:-1])); assert len(got)==46
            order=list(map(int,got[2:9])); assert sorted(order)==list(range(7)) and order==got[2:9]
            peak,trace=simulate(REORDER,order)
            assert got[:2]==[better,natural] and peak==better and got[9:30]==trace and got[30:]==expected()
            r=run(8); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,r.stderr)
    print(f"PASS executable tensor graph: 32 exact outputs, peaks {best}/{baseline} and {better}/{natural}, seven refusals")
if __name__=="__main__": main()
