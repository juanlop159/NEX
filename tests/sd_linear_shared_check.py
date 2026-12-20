"""Independent dyadic projection and tile-shape checks."""
import pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_linear_shared.nex").resolve()
    data,p=fixture()
    def linear(x,name,rows,di,co,bias):
        w=p[name+".weight"][1]; b=p[name+".bias"][1] if bias else [0]*co
        return [sum(x[r*di+i]*w[j*di+i] for i in range(di))+b[j] for r in range(rows) for j in range(co)]
    want=linear([(i*7%19-9)/16 for i in range(15)],"down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k",3,5,4,False)
    want+=linear([(i*13%31-15)/32 for i in range(24)],"down_blocks.0.attentions.0.proj_in",6,4,4,True)
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD shared linear tiles"
            assert list(map(float,lines[:-1]))==want
            hit=subprocess.run(prefix+[str(src),"5"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert hit.returncode==0,(mode,hit.stderr)
            assert hit.stdout.strip()=="PASS packed weight cache budget and session isolation"
            for n in (1,2,3,4,6,7):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS shared linear: 36 exact values, tail tile, packed cache budget/session isolation and six refusals")
if __name__=="__main__": main()
