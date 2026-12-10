"""Independent target-gather camera projection and visibility oracle."""
import math,pathlib,subprocess,sys,tempfile
def expected():
    w,h=5,3; n=w*h; depth=[1 if i%w==2 else 2 for i in range(n)]
    for yaw,tx,ty,tz in ((0,0,0,0),(0,.5,0,0),(0,.25,-.25,0),(0,0,0,-1.5),(.2,-.25,0,0)):
        pts=[]
        for i,d in enumerate(depth):
            x=(i%w-2)*d/2; y=(i//w-1)*d/2
            X=x*math.cos(yaw)+d*math.sin(yaw)+tx
            Y=y+ty; Z=d*math.cos(yaw)-x*math.sin(yaw)+tz
            if i and Z>=.25: pts.append((i,2*X/Z+2,2*Y/Z+1,Z))
        values=[]; count=0
        for i in range(n):
            taps=[]
            for j,u,v,z in pts:
                weight=max(0,1-abs(i%w-u))*max(0,1-abs(i//w-v))
                if weight>0: taps.append((j,z,weight))
            near=min((z for _,z,_ in taps),default=0)
            visible=[(j,q) for j,z,q in taps if z==near]
            mass=sum(q for _,q in visible)
            a=sum((j+1)*q for j,q in visible)/mass if mass else 0
            b=sum((2*j-7)*q for j,q in visible)/mass if mass else 0
            target=0 if i%4==0 else near+.5 if i%4==1 else near
            valid=int(mass>=.5 and near>0 and target>0 and abs(near-target)<=.125)
            count+=valid; values.extend((a,b,mass,near,valid))
        yield [count,n-count,*values]
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("depth_project.nex").resolve()
    want=[v for row in expected() for v in row]; assert len(want)==385
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS depth reprojection and visibility certificate"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)
            for i,(a,b) in enumerate(zip(got,want)):
                if i%77<2 or (i%77-2)%5==4: assert a==b,(mode,i,a,b)
                else: assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
            for n in (1,2,3,4,5):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS depth reprojection: 385 independent values and five refusals")
if __name__=="__main__": main()
