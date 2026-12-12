"""Independent exact dyadic and sequential-f64 convolution oracle."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_conv_gemm.nex").resolve()
    data,p=fixture(); name="down_blocks.0.downsamplers.0.conv"
    w=p[name+".weight"][1]; b=p[name+".bias"][1]
    def conv(x,stride):
        out=[]
        for y in range(0,8,stride):
            for z in range(0,6,stride):
                for o in range(4):
                    v=b[o]
                    for dy in range(3):
                        for dx in range(3):
                            yy,xx=y+dy-1,z+dx-1
                            if 0<=yy<8 and 0<=xx<6:
                                for i in range(4): v+=x[(yy*6+xx)*4+i]*w[((o*4+i)*3+dy)*3+dx]
                    out.append(v)
        return out
    x=[(i*13%53-26)/32 for i in range(192)]
    exact=conv(x,1)+conv(x,2)
    want=conv([math.sin(i+1)/3 for i in range(192)],1)
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD patch matrix convolution"
            got=list(map(float,lines[:-1])); assert len(got)==432
            assert got[:240]==exact
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got[240:],want))
            for n in (1,2,3,4):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD patch matrix: 240 exact dyadic, 192 non-dyadic, exact kernel parity and four refusals")
if __name__=="__main__": main()
