"""Independent set-state Dijkstra and schedule replay for generated graphs."""
import heapq
import pathlib
import subprocess
import sys
import tempfile

def corpus():
    seed=103
    for trial in range(12):
        n=8+trial%9
        a=[-1]; b=[-1]; cost=[0]
        for i in range(1,n):
            seed=(seed*16807)%2147483647; a.append(seed%i)
            seed=(seed*16807)%2147483647; b.append(seed//3%i if seed%3 else -1)
            seed=(seed*16807)%2147483647; cost.append(1+seed%17)
        yield a,b,cost

def optimal(a,b,cost,cap):
    # Frozenset states and heapq; no bit masks or heuristic.
    start=frozenset({0}); distance={start:0}; serial=0
    pending=[(0,serial,start)]
    while pending:
        d,_,s=heapq.heappop(pending)
        if d!=distance[s]: continue
        if len(a)-1 in s: return d
        for i in range(1,len(a)):
            if i in s: t=s-{i}; edge=0
            elif len(s)<cap and a[i] in s and (b[i]<0 or b[i] in s):
                t=s|{i}; edge=cost[i]
            else: continue
            if d+edge<distance.get(t,10**12):
                distance[t]=d+edge; serial+=1; heapq.heappush(pending,(d+edge,serial,t))
    return None

def check(lines):
    assert lines[-1]=="PASS generated activation scheduling corpus"
    values=iter(map(int,lines[:-1])); solved=0; inconclusive=0; impossible=0; fast=0
    for trial,(a,b,cost) in enumerate(corpus()):
        for cap in range(2,6):
            t,k,status,spent,expanded,bound,path=(next(values) for _ in range(7))
            assert (t,k)==(trial,cap) and status in (0,1,2) and 0<=expanded<=8192 and 0<=path<=3
            want=optimal(a,b,cost,cap)
            if status==0:
                assert want is None and spent==bound==0 and path==3
                impossible+=1; continue
            if status==2:
                assert expanded==8192 and spent==0 and path==3 and (want is None or bound<=want)
                inconclusive+=1; continue
            assert spent==bound==want
            peak,count,steps=(next(values) for _ in range(3)); s={0}; actual_peak=1; actual_count=actual_cost=0
            for _ in range(steps):
                action=next(values); i=abs(action)
                assert 1<=i<len(a)
                if action>0:
                    assert i not in s and len(s)<cap and a[i] in s and (b[i]<0 or b[i] in s)
                    s.add(i); actual_peak=max(actual_peak,len(s)); actual_count+=1; actual_cost+=cost[i]
                else:
                    assert i in s; s.remove(i)
            assert len(a)-1 in s and (peak,count,spent)==(actual_peak,actual_count,actual_cost)
            solved+=1
            if path<3: assert expanded==0; fast+=1
    assert next(values,None) is None
    assert solved>0 and impossible>0 and fast>0
    print(f"PASS generated scheduling: 48 cases, {solved} optimal, {impossible} infeasible, {inconclusive} inconclusive, {fast} fast-path")

def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("recompute_generated.nex").resolve()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src)],cwd=tmp,capture_output=True,text=True,timeout=900)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            check(r.stdout.splitlines())
if __name__=="__main__": main()
