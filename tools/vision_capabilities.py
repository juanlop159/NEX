"""Discover the actual Vision primitive contract before creating render output."""
import os,subprocess
from vision_io import ROOT,parse,require
ARITIES={"vision_affine":10,"vision_norm":6,"vision_attention":6,"vision_up":6,
         "vision_join":4,"vision_add":2,"vision_activate":3}
ENTRY="tools/vision_capabilities.nex"
def capabilities(binary):
    q=subprocess.run([str(binary),"run",str(ROOT/ENTRY)],cwd=ROOT,
                     env=dict(os.environ,NEX_NO_UPDATE="1"),capture_output=True,timeout=60)
    require(q.returncode==0,"Vision capability query failed")
    r=parse(q.stdout)
    require(type(r) is dict and set(r)==set(ARITIES) and all(type(v) is int for v in r.values()),"malformed Vision capability report")
    missing={k:dict(expected=n,actual=r[k]) for k,n in ARITIES.items() if r[k]!=n}
    return dict(available=not missing,arities=r,missing=missing)
def require_capabilities(binary):
    report=capabilities(binary)
    require(report["available"],"host lacks Vision inference primitives; use a compatible tagged Vision build")
    return report
