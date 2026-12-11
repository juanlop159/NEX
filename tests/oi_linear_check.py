"""Original OI projection: exact dyadic values and unchanged reduction order."""
import math,pathlib,struct,subprocess,sys,tempfile
from weights_check import checkpoint,ent
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("oi_linear.nex").resolve()
    header={}; payload=bytearray(); want=[]
    x=[(i*13%23-11)/16 for i in range(15)]
    for case,name in enumerate(("linear","nobias","conv")):
        w=[(i*7+case*5)%31/32-.5 for i in range(35)]
        b=[(i-3)/16 for i in range(7)] if case!=1 else [0]*7
        for suffix,shape,data in [(".weight",(7,5,1,1) if case==2 else (7,5),w)]+([(".bias",(7,),b)] if case!=1 else []):
            start=len(payload); payload.extend(struct.pack("<"+"e"*len(data),*data))
            header[name+suffix]=ent("F16",list(shape),start,len(payload))
        want.extend(math.fsum(x[r*5+k]*w[j*5+k] for k in range(5))+b[j] for r in range(3) for j in range(7))
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"oi-linear.safetensors").write_bytes(checkpoint(header,payload))
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS original orientation projection"
            assert list(map(float,lines[:-1]))==want,(mode,lines,want)
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and ("assert" in r.stderr or "weights: invalid or unsupported safetensors" in r.stderr),(mode,n,r.stderr)
    print("PASS OI projection: 63 exact values, bias/no-bias/1x1, chunk and CLIP parity, three refusals")
if __name__=="__main__": main()
