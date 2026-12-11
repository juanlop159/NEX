#!/usr/bin/env python3
"""Validate live stage events and unchanged numerical output; hosted only."""
import math,pathlib,subprocess,sys,tempfile
from sd_unet_check import fixture,reference
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve(); src=pathlib.Path(__file__).with_name("sd_unet.nex").resolve()
    data,p=fixture(); want=reference(p,False)+reference(p,True)
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp)/"sd-unet-fixture.safetensors").write_bytes(data)
        for mode in ("run","interpret"):
            r=subprocess.run([str(exe),mode,str(src),"5"],cwd=tmp,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,(mode,r.stderr,r.stdout[-1000:])
            lines=r.stdout.splitlines(); assert lines[-1]=="PASS SD complete bounded topology"
            stages=[s.split() for s in lines[:-1] if s.startswith("STAGE ")]
            values=[float(s) for s in lines[:-1] if not s.startswith("STAGE ")]
            assert len(stages)==64 and len(values)==448
            for i,line in enumerate(stages):
                label,stage,count,elapsed=line
                assert int(stage)==i%32+1 and int(count)==want[(i//32)*224+(i%32)*3]
                assert math.isfinite(float(elapsed)) and float(elapsed)>=0
            for i,(a,b) in enumerate(zip(values,want)):
                assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-8),(mode,i,a,b)
    print("PASS SD live profile: 64 stage events and 448 independent values per hosted route")
if __name__=="__main__": main()
