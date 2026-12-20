#!/usr/bin/env python3
"""Maintainer-only compile gate. Does not run a creator job or open weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
ENV=dict(os.environ,NEX_NO_UPDATE="1")

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def git(root,*args):
    return subprocess.check_output(["git",*args],cwd=root,text=True,timeout=30).strip()

def checkout(root,expected):
    if git(root,"rev-parse","HEAD")!=expected:
        raise ValueError("checkout SHA mismatch")
    if git(root,"status","--porcelain","--untracked-files=no"):
        raise ValueError("tracked checkout is dirty")

def gate(root,binary,expected,entries,out,timeout):
    root=root.resolve(strict=True);binary=binary.resolve(strict=True)
    if out.exists() or out.is_symlink():raise FileExistsError(out)
    if not 1<=timeout<=1800:raise ValueError("invalid timeout")
    checkout(root,expected)
    paths=[]
    for entry in entries:
        p=(root/entry).resolve(strict=True)
        rel=p.relative_to(root).as_posix()
        if p.suffix!=".nex" or not p.is_file() or rel in paths:
            raise ValueError("invalid or duplicate entry: "+entry)
        git(root,"ls-files","--error-unmatch","--",rel)
        paths.append(rel)
    if not paths:raise ValueError("no entrypoints")
    report=dict(schema="nex-creator-compile-gate/1",head=expected,
                executable_sha256=sha(binary),scope="compile only; tracked checkout clean; not runtime validation",
                source_sha256={p:sha(root/p) for p in paths},entries=[])
    with tempfile.TemporaryDirectory(prefix="nex-compile-gate-") as tmp:
        for rel in paths:
            cmd=[str(binary),"check",str(root/rel)]
            try:
                r=subprocess.run(cmd,cwd=tmp,env=ENV,capture_output=True,text=True,
                                 errors="replace",timeout=timeout)
                row=dict(entry=rel,exit_code=r.returncode,status="pass" if r.returncode==0 else "fail",
                         stdout=r.stdout[-8192:],stderr=r.stderr[-8192:])
            except subprocess.TimeoutExpired:
                row=dict(entry=rel,exit_code=None,status="timeout",stdout="",stderr="compiler timeout")
            report["entries"].append(row)
            print(row["status"].upper(),rel,flush=True)
    checkout(root,expected)
    if sha(binary)!=report["executable_sha256"] or any(sha(root/p)!=v for p,v in report["source_sha256"].items()):
        raise ValueError("compiler or entrypoint changed during gate")
    report["passed"]=all(x["status"]=="pass" for x in report["entries"])
    with out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    return report["passed"]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nex",type=Path)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--timeout",type=int,default=180)
    p.add_argument("entries",nargs="+")
    a=p.parse_args()
    return 0 if gate(ROOT,a.nex,a.expect_sha,a.entries,a.out,a.timeout) else 1

if __name__=="__main__":raise SystemExit(main())
