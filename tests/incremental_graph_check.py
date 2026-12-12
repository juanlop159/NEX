"""Independent dense graph and structural convolution work oracle."""
import math
import pathlib
import subprocess
import sys
import tempfile
import recompute_generated_check

H,W,C=5,7,2
N=7
A=(-1,0,1,2,0,3,5)
B=(-1,-1,-1,-1,-1,4,-1)
K0=[0.0]*36
K0[8]=K0[27]=1.0
K1=[((i*5)%17-8)/32 for i in range(36)]
K2=[((i*11)%23-11)/32 for i in range(36)]
def conv(x,k):
    out=[]
    for y in range(H):
        for z in range(W):
            for c in range(C):
                s=0.0
                for a in range(max(0,y-1),min(H,y+2)):
                    for b in range(max(0,z-1),min(W,z+2)):
                        for j in range(C):
                            s+=x[(a*W+b)*C+j]*k[(c*9+(a-y+1)*3+b-z+1)*C+j]
                out.append(s)
    return out
def evaluate(x,mode):
    a=conv(x,K0); b=[max(0,v) for v in a]; c=conv(b,K1)
    if mode:
        mean=math.fsum(x)/len(x)
        den=math.sqrt(math.fsum((v-mean)**2 for v in x)/len(x)+1e-5)
        d=[(v-mean)/den*(1+i%2*.25)+(.125 if i%2==0 else -.25) for i,v in enumerate(x)]
    else: d=[max(0,v) for v in x]
    e=[u+v for u,v in zip(c,d)]
    return [x.copy(),a,b,c,d,e,conv(e,K2)]
def diff(a,b): return {i//C for i,(x,y) in enumerate(zip(a,b)) if x!=y}
def support(src):
    return sum(any(abs(y-a//W)<=1 and abs(x-a%W)<=1 for a in src) for y in range(H) for x in range(W))
def expected(local=False):
    out=[]
    for mode in (0,1):
        x=[((i*7)%19-9)/16 for i in range(H*W*C)]
        old=evaluate(x,mode); version=0
        for f in range(4):
            if f==0: x[0]+=.125
            if f==2: x[2]+=.5
            if f==3: x[0]-=.125; x[2]-=.5
            new=evaluate(x,mode)
            changed=[diff(a,b) for a,b in zip(old,new)]
            version+=bool(changed[0])
            for i in range(N):
                work=0
                if i in (1,3,6): work=support(changed[A[i]])
                elif i and (changed[A[i]] or (B[i]>=0 and changed[B[i]])):
                    if local and not (i==4 and mode): work=len(changed[A[i]] | (changed[B[i]] if B[i]>=0 else set()))
                    else: work=H*W
                out.extend((work,len(changed[i])))
            out.extend((version,*new[6])); old=new
    return out
def group_expected():
    x=[((i*7)%23-11)/16 for i in range(90)]
    gain=(1,1.25,0,0,.75,1); bias=(0,0,.125,-.25,0,0)
    def norm(a):
        out=[0.0]*90
        for g in range(3):
            indices=[i*6+g*2+j for i in range(15) for j in range(2)]
            mean=sum(a[i] for i in indices)/30
            den=math.sqrt(sum((a[i]-mean)**2 for i in indices)/30+1e-5)
            for i in indices: out[i]=(a[i]-mean)/den*gain[i%6]+bias[i%6]
        return out
    out=[]; old=norm(x)
    for f in range(5):
        prev=x.copy()
        if f==0: x[0]+=.125
        if f==1: x[2]+=.25
        if f==2: x[7]-=.125; x[10]+=.25
        if f==3: x[1]+=.25; x[3]-=.125; x[5]+=.125
        groups={i%6//2 for i,(a,b) in enumerate(zip(prev,x)) if a!=b}
        new=norm(x)
        changed={i//6 for i,(a,b) in enumerate(zip(old,new)) if a!=b}
        out.extend((len(groups),len(changed),len(changed),*new)); old=new
    return out
def recompute_oracle(cap):
    # Independent relaxation over sets, no integer masks or Dijkstra.
    from itertools import combinations
    a=(-1,0,1,1,2,3,5,6); b=(-1,0,-1,0,-1,-1,4,1)
    cost=(0,3,2,4,1,5,2,3)
    states=[frozenset((0,*r)) for k in range(cap) for r in combinations(range(1,8),k)]
    d={frozenset((0,)):0}
    for _ in range(len(states)):
        changed=False
        for s in states:
            if s not in d: continue
            for i in range(1,8):
                if i in s: t=s-{i}; w=0
                elif len(s)<cap and a[i] in s and (b[i]<0 or b[i] in s):
                    t=s|{i}; w=cost[i]
                else: continue
                if d[s]+w<d.get(t,10**9): d[t]=d[s]+w; changed=True
        if not changed: break
    return min((v for s,v in d.items() if 7 in s),default=None)
def recompute_check(lines):
    assert lines[-1]=="PASS bounded optimal recomputation"
    vals=iter(map(int,lines[:-1]))
    a=(-1,0,1,1,2,3,5,6); b=(-1,0,-1,0,-1,-1,4,1); cost=(0,3,2,4,1,5,2,3)
    for cap in range(1,9):
        feasible,spent=next(vals),next(vals); want=recompute_oracle(cap)
        assert feasible==int(want is not None) and spent==(want or 0)
        if not feasible: continue
        peak,count,n=next(vals),next(vals),next(vals)
        live={0}; actual_peak=1; actual_count=actual_cost=0
        for _ in range(n):
            step=next(vals); i=abs(step); assert 1<=i<8
            if step>0:
                assert i not in live and len(live)<cap and a[i] in live and (b[i]<0 or b[i] in live)
                live.add(i); actual_peak=max(actual_peak,len(live)); actual_count+=1; actual_cost+=cost[i]
            else:
                assert i in live; live.remove(i)
        assert 7 in live and (peak,count,spent)==(actual_peak,actual_count,actual_cost)
    assert next(vals,None) is None
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("incremental_graph.nex").resolve()
    budget=src.with_name("incremental_graph_budget.nex")
    live=src.with_name("incremental_graph_live.nex")
    local=src.with_name("incremental_graph_local.nex")
    calibrated=src.with_name("incremental_graph_calibrated.nex")
    grouped=src.with_name("incremental_graph_grouped.nex")
    recompute=src.with_name("recompute_plan.nex")
    astar=src.with_name("recompute_astar.nex")
    hybrid=src.with_name("recompute_hybrid.nex")
    normcal=src.with_name("incremental_graph_norm_calibrated.nex")
    want=expected(); assert len(want)==680
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            def run(n): return subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
            r=run(0); assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS persistent neural DAG"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)
            for i,(a,b) in enumerate(zip(got,want)):
                if i<340 or i%85<15: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in range(1,7):
                r=run(n); assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(budget),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0 and r.stdout.strip()=="PASS graph cache budget and retained payload",(mode,r.stdout,r.stderr)
            for n in (1,2):
                r=subprocess.run(prefix+[str(budget),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(local),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS local exact neural DAG"
            got=list(map(float,lines[:-1])); local_want=expected(local=True)
            assert len(got)==len(local_want)==680
            for i,(a,b) in enumerate(zip(got,local_want)):
                if i<340 or i%85<15: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in (5,6):
                r=subprocess.run(prefix+[str(local),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(live),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout,r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS demand-driven activation lifetimes"
            assert list(map(int,lines[:-1]))==[1,0,2,1,2,2,2,3,2,1,3,4,2,2,4,5],(mode,lines)
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(live),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(calibrated),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0 and r.stdout.strip()=="PASS explicit convolution crossover and exact graph parity",(mode,r.stdout,r.stderr)
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(calibrated),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(grouped)],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS group-scoped normalization and exact graph parity"
            got=list(map(float,lines[:-1])); want_groups=group_expected()
            assert len(got)==len(want_groups)==465
            for i,(a,b) in enumerate(zip(got,want_groups)):
                if i%93<3: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            r=subprocess.run(prefix+[str(normcal),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            lines=r.stdout.splitlines()
            assert lines[-1]=="PASS calibrated group-scoped normalization"
            got=list(map(float,lines[:-1])); want_groups=group_expected()
            assert len(got)==len(want_groups)==465
            for i,(a,b) in enumerate(zip(got,want_groups)):
                if i%93<3: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(normcal),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(recompute),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
            recompute_check(r.stdout.splitlines())
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(recompute),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            for selector in (0,5):
                r=subprocess.run(prefix+[str(astar),str(selector)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==0,(mode,r.stdout[-500:],r.stderr)
                lines=r.stdout.splitlines(); assert lines[-1]=="PASS bounded A-star recomputation"
                vals=list(map(int,lines[:-1]))
                if selector==0:
                    assert len(vals)==25
                    for cap in range(1,9):
                        feasible,spent,expanded=vals[3*(cap-1):3*cap]; want_cost=recompute_oracle(cap)
                        assert feasible==int(want_cost is not None) and spent==(want_cost or 0) and 0<=expanded<=128
                    assert 0<=vals[-1]<=23
                else: assert len(vals)==3 and vals[0]==31 and 0<vals[1]<=8192 and vals[2]<=4
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(astar),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
            r=subprocess.run(prefix+[str(hybrid),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0 and r.stdout.strip()=="PASS certified hybrid scheduling",(mode,r.stdout,r.stderr)
            for n in (1,2):
                r=subprocess.run(prefix+[str(hybrid),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    recompute_generated_check.main(command)
    print("PASS certified hybrid scheduling and two refusals")
    print("PASS bounded A-star recomputation: exact eight-node oracle, 16-node extension and limit status")
    print("PASS bounded recomputation: eight capacities and four refusals")
    print("PASS persistent neural DAG: 680 values/metadata, eight transitions, six refusals")
    print("PASS graph cache budget: exact retained payload and two refusals")
    print("PASS local exact DAG: 680 independent values/metadata and two refusals")
    print("PASS explicit crossover and four refusals")
    print("PASS group-scoped normalization: 465 independent values/metadata")
if __name__=="__main__": main()
