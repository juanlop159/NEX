"""Independent dense graph and structural convolution work oracle."""
import math
import pathlib
import subprocess
import sys
import tempfile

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
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("incremental_graph.nex").resolve()
    budget=src.with_name("incremental_graph_budget.nex")
    live=src.with_name("incremental_graph_live.nex")
    local=src.with_name("incremental_graph_local.nex")
    calibrated=src.with_name("incremental_graph_calibrated.nex")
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
    print("PASS persistent neural DAG: 680 values/metadata, eight transitions, six refusals")
    print("PASS graph cache budget: exact retained payload and two refusals")
    print("PASS local exact DAG: 680 independent values/metadata and two refusals")
    print("PASS explicit crossover and four refusals")
if __name__=="__main__": main()
