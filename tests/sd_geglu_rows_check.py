"""Independent GEGLU scalar oracle and exact row-tile parity."""
import math,pathlib,subprocess,sys,tempfile
from sd_transformer_check import fixture
def main(command=None):
    if not __debug__: raise SystemExit("assertions must be enabled")
    variants=[("native",command)] if command is not None else [(m,[str(pathlib.Path(sys.argv[1]).resolve()),m]) for m in ("run","interpret")]
    src=pathlib.Path(__file__).with_name("sd_geglu_rows.nex").resolve(); data,p=fixture()
    x=[(i*7%23-11)/16 for i in range(28)]
    w=p["ff.net.0.proj.weight"]; b=p["ff.net.0.proj.bias"]
    v=p["ff.net.2.weight"]; c=p["ff.net.2.bias"]; want=[]
    for r in range(7):
        a=[math.fsum(x[r*4+i]*w[j*4+i] for i in range(4))+b[j] for j in range(10)]
        g=[a[i]*a[i+5]*.5*math.erfc(-a[i+5]/math.sqrt(2)) for i in range(5)]
        want.extend(math.fsum(g[i]*v[j*5+i] for i in range(5))+c[j] for j in range(4))
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-transformer.safetensors").write_bytes(data)
        for mode,prefix in variants:
            r=subprocess.run(prefix+[str(src),"0"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr)
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD GEGLU row tiling"
            got=list(map(float,lines[:-1])); assert len(got)==len(want)==28
            assert all(math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8) for a,b in zip(got,want))
            for n in (1,2,3):
                r=subprocess.run(prefix+[str(src),str(n)],cwd=tmp,capture_output=True,text=True,timeout=300)
                assert r.returncode==1 and not r.stdout and "assert" in r.stderr,(mode,n,r.stderr)
    print("PASS SD GEGLU rows: 28 independent values, exact tile 1/3/7 parity, three refusals")
if __name__=="__main__": main()
