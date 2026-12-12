"""Independent pixel-set oracle for sparse halo repair."""
import pathlib,subprocess,sys,tempfile
def expected():
    h,w=5,7; result=[]
    for missing in (set(),{0,16,34},set(range(h*w))):
        ids=sorted({(i//w//2,i%w//3) for i in missing})
        boxes=[]; core=read=0
        for ty,tx in ids:
            y,x=ty*2,tx*3; y1,x1=min(h,y+2),min(w,x+3)
            box=[y,x,y1,x1,max(0,y-1),max(0,x-1),min(h,y1+1),min(w,x1+1)]
            boxes.extend(box); core+=(y1-y)*(x1-x); read+=(box[6]-box[4])*(box[7]-box[5])
        result.extend((len(ids),len(missing),core,read,*boxes))
        for i in range(h*w): result.extend((100+i,200+i) if i in missing else (i,-i))
    return result
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("depth_repair.nex").resolve(); want=expected()
    with tempfile.TemporaryDirectory() as tmp:
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS sparse depth repair"
            assert list(map(int,lines[:-1]))==want,(mode,lines)
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print(f"PASS sparse repair: {len(want)} exact values and four refusals")
if __name__=="__main__": main()
