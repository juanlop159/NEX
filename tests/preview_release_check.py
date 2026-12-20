"""Exercise the preview promotion gate on local files, not a release API."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from preview_release_check import verify,TARGETS
VERSION="0.0.18"
SOURCE="a"*40

def prepare(root):
    for name in ("anvil-study.svg",*("nex-"+t+".tar.gz" for t in TARGETS)):
        data=(name+"\n").encode()
        (root/name).write_bytes(data)
        (root/(name+".sha256")).write_text(hashlib.sha256(data).hexdigest()+"  "+name+"\n")
    for t in TARGETS:
        (root/("nex-"+t+".version.txt")).write_text(VERSION+"\n")
        (root/("nex-"+t+".source.txt")).write_text(SOURCE+"\n")

def refuse(root,version=VERSION,source=SOURCE):
    try:verify(root,version,source)
    except (OSError,ValueError):return
    raise AssertionError("invalid release accepted")

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/"dist";root.mkdir();prepare(root)
        assert verify(root,VERSION,SOURCE)=="v0.0.18-preview.1"
        frozen={p.name:p.read_bytes() for p in root.iterdir()}
        count=0
        for name,data in frozen.items():
            path=root/name
            path.unlink();refuse(root);path.write_bytes(data);count+=1
            path.write_bytes(b"");refuse(root);path.write_bytes(data);count+=1
            path.write_bytes(data+b"x");refuse(root);path.write_bytes(data);count+=1
            alias=Path(tmp)/"alias";alias.write_bytes(data)
            path.unlink();path.symlink_to(alias);refuse(root)
            path.unlink();path.write_bytes(data);alias.unlink();count+=1
        extra=root/"unexpected.tar.gz";extra.write_bytes(b"x");refuse(root);extra.unlink();count+=1
        name="nex-linux-amd64.tar.gz";path=root/(name+".sha256")
        for bad in ("../"+name,"/tmp/"+name,"nex-darwin-arm64.tar.gz"):
            path.write_text(hashlib.sha256((root/name).read_bytes()).hexdigest()+"  "+bad+"\n")
            refuse(root);count+=1
        path.write_bytes(frozen[path.name])
        for version,source in (("0.0.19",SOURCE),("../0.0.18",SOURCE),(VERSION,"b"*40),(VERSION,"a"*39)):
            refuse(root,version,source);count+=1
        assert {p.name:p.read_bytes() for p in root.iterdir()}==frozen
        assert verify(root,VERSION,SOURCE)=="v0.0.18-preview.1"
    print("PASS",count,"invalid artifact set, metadata, checksum and identity controls")
if __name__=="__main__":main()
