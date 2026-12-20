"""Fail-closed verification of an exact, two-platform preview artifact set."""
import argparse
import hashlib
from pathlib import Path
import re
import stat

TARGETS=("linux-amd64","darwin-arm64")

def need(ok,message):
    if not ok:raise ValueError(message)

def regular(path):
    need(stat.S_ISREG(path.lstat().st_mode) and path.stat().st_size>0,
         "expected nonempty regular file: "+path.name)
    return path

def small(path,limit=256):
    regular(path)
    need(path.stat().st_size<=limit,"oversized metadata: "+path.name)
    return path.read_bytes()

def digest(path):
    h=hashlib.sha256()
    with regular(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):h.update(chunk)
    return h.hexdigest()

def verify(root,version,source):
    need(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",version) is not None,"invalid version")
    need(re.fullmatch(r"[0-9a-f]{40}",source) is not None,"invalid source commit")
    need(root.is_dir() and not root.is_symlink(),"invalid artifact directory")
    payloads=["anvil-study.svg"]
    expected={"anvil-study.svg","anvil-study.svg.sha256"}
    for target in TARGETS:
        stem="nex-"+target
        archive=stem+".tar.gz"
        payloads.append(archive)
        expected.update((archive,archive+".sha256",stem+".version.txt",stem+".source.txt"))
    need({p.name for p in root.iterdir()}==expected,"unexpected or missing release artifacts")
    for target in TARGETS:
        stem="nex-"+target
        need(small(root/(stem+".version.txt"))==(version+"\n").encode(),"platform version differs: "+target)
        need(small(root/(stem+".source.txt"))==(source+"\n").encode(),"platform source differs: "+target)
    for name in payloads:
        declared=small(root/(name+".sha256"))
        need(re.fullmatch(rb"[0-9a-f]{64}  "+re.escape(name.encode())+rb"\n",declared) is not None,
             "invalid checksum manifest: "+name)
        need(digest(root/name)==declared[:64].decode(),"artifact checksum differs: "+name)
    return "v"+version+"-preview.1"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dist",type=Path,required=True);p.add_argument("--version",required=True);p.add_argument("--source",required=True)
    a=p.parse_args()
    try:print(verify(a.dist,a.version,a.source))
    except (OSError,ValueError) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
