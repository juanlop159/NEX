"""Verify an exported worker artifact on any Python 3.11+ client without NEX or models."""
import argparse
import hashlib
import json
from pathlib import Path
import re

KEYS={"schema","job","variant","mime_type","relative_path","bytes","sha256","project_sha256","quality","delivery"}
HEX=re.compile(r"[a-f0-9]{64}\Z")
def need(ok,message):
    if not ok:raise ValueError(message)
def unique(pairs):
    result={}
    for k,v in pairs:
        need(k not in result,"duplicate receipt field");result[k]=v
    return result
def verify(receipt,png):
    need(receipt.is_file() and not receipt.is_symlink(),"invalid receipt file")
    with receipt.open("rb") as f:raw=f.read(16385)
    need(len(raw)<=16384,"receipt exceeds limit")
    r=json.loads(raw.decode("utf-8"),object_pairs_hook=unique)
    need(type(r) is dict and set(r)==KEYS and r["schema"]=="nex-creator-artifact/1","invalid receipt")
    need(type(r["job"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",r["job"]),"invalid job")
    need(type(r["variant"]) is str and re.fullmatch(r"image-0[1-4]",r["variant"]),"invalid variant")
    need(r["relative_path"]=="exports/"+r["variant"]+".png" and r["mime_type"]=="image/png","unsupported artifact")
    need(type(r["bytes"]) is int and 8<=r["bytes"]<=2*1024*1024,"invalid byte count")
    need(all(type(r[k]) is str and HEX.fullmatch(r[k]) for k in ("sha256","project_sha256")),"invalid hash")
    need(r["quality"]=="unverified","unsupported quality claim")
    need(png.is_file() and not png.is_symlink(),"invalid artifact file")
    with png.open("rb") as f:data=f.read(r["bytes"]+1)
    need(len(data)==r["bytes"] and data.startswith(b"\x89PNG\r\n\x1a\n"),"artifact length/signature differs")
    need(hashlib.sha256(data).hexdigest()==r["sha256"],"artifact hash differs")
    return dict(schema="nex-client-verification/1",job=r["job"],variant=r["variant"],bytes=len(data),
                sha256=r["sha256"],verified=True,scope="byte integrity against supplied receipt, not remote authenticity or image quality")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("receipt",type=Path);p.add_argument("png",type=Path)
    a=p.parse_args()
    try:print(json.dumps(verify(a.receipt,a.png),sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError,RecursionError) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
