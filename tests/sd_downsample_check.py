"""Independent padding-1 stride-two convolution oracle, F16 original layout."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_downsample.nex").resolve(); data,p=fixture()
    name="down_blocks.0.downsamplers.0.conv"; w=p[name+".weight"][1]; b=p[name+".bias"][1]
    x=[(i*13%53-26)/32 for i in range(8*6*4)]
    want=[b[o]+math.fsum(x[(yy*6+xx)*4+i]*w[((o*4+i)*3+dy)*3+dx]
          for dy in range(3) for dx in range(3) for i in range(4)
          for yy,xx in [(y+dy-1,z+dx-1)] if 0<=yy<8 and 0<=xx<6)
          for y in range(0,8,2) for z in range(0,6,2) for o in range(4)]
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD selected stride two"
            got=list(map(float,lines[:-1])); assert got==want,(mode,got,want)
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD selected downsample: 48 exact values, dense/chunk parity, three refusals")
if __name__=="__main__": main()
