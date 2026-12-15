#!/usr/bin/env python3
"""Prepare and independently check immutable IO sidecars for selected OI tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile

WIDTH={"F32":4,"F16":2,"BF16":2}
MAX_FILE=274877906944
MAX_HEADER=65536
NAME=re.compile(r"[A-Za-z0-9_.-]{1,256}\Z")
CHUNK=1048576

def need(ok,msg):
    if not ok:raise ValueError(msg)

def unique(pairs):
    obj={}
    for key,val in pairs:
        need(key not in obj,"duplicate JSON key");obj[key]=val
    return obj

def stamp(f):
    s=os.fstat(f.fileno())
    need(stat.S_ISREG(s.st_mode) and s.st_size<=MAX_FILE,"invalid regular file")
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns

def exact(f,at,n):
    f.seek(at);data=f.read(n);need(len(data)==n,"short read");return data

def index(f):
    size=stamp(f)[2];n=struct.unpack("<Q",exact(f,0,8))[0]
    need(2<=n<=MAX_HEADER and n+8<=size,"invalid header size")
    raw=exact(f,8,n)
    need(raw.startswith(b"{"),"invalid header start")
    table=json.loads(raw.decode("ascii"),object_pairs_hook=unique)
    need(type(table) is dict and 0<len(table)<=1024,"invalid tensor table")
    ranges=[];entries={}
    for name,e in table.items():
        if name=="__metadata__":
            need(type(e) is dict and all(type(k) is str and type(v) is str for k,v in e.items()),"invalid metadata")
            continue
        need(NAME.fullmatch(name) and type(e) is dict and set(e)=={"dtype","shape","data_offsets"},"invalid descriptor")
        dtype=e["dtype"];shape=e["shape"];offset=e["data_offsets"]
        need(type(dtype) is str and dtype in WIDTH,"unsupported dtype")
        need(type(shape) is list and len(shape)<=8,"invalid shape")
        count=1
        for dim in shape:
            need(type(dim) is int and dim>0,"invalid dimension");count*=dim
        need(type(offset) is list and len(offset)==2 and all(type(x) is int for x in offset),"invalid offsets")
        a,b=offset;need(0<=a<b<=size-8-n and b-a==count*WIDTH[dtype],"invalid tensor extent")
        ranges.append((a,b));entries[name]=(dtype,shape,8+n+a)
    pos=0
    for a,b in sorted(ranges):
        need(a==pos,"overlap or gap");pos=b
    need(pos==size-8-n,"unclaimed bytes")
    return entries

def selected(table,names):
    need(0<len(names)<=32 and len(set(names))==len(names),"invalid tensor selection")
    out={}
    for name in names:
        need(name in table,"tensor not found: "+name)
        dtype,shape,at=table[name]
        need(len(shape)==2 and 1<=shape[0]<=8192 and 1<=shape[1]<=65536,"unsupported OI shape")
        out[name]=(dtype,shape,at)
    return out

def digest(f):
    f.seek(0);h=hashlib.sha256()
    while True:
        data=f.read(1024*1024)
        if not data:return h.hexdigest()
        h.update(data)

def finite(raw,dtype):
    fmt="<I" if dtype=="F32" else "<H"
    mask={"F32":0x7f800000,"BF16":0x7f80,"F16":0x7c00}[dtype]
    need(all(bits&mask!=mask for (bits,) in struct.iter_unpack(fmt,raw)),"nonfinite selected weight")

def header(entries):
    pos=0;out={}
    for name,(dtype,(o,i),_) in entries.items():
        end=pos+o*i*WIDTH[dtype]
        out[name]=dict(dtype=dtype,shape=[i,o],data_offsets=[pos,end]);pos=end
    raw=json.dumps(out,separators=(",",":"),ensure_ascii=True).encode("ascii")
    raw+=b" "*(-len(raw)%8);need(len(raw)<=MAX_HEADER,"sidecar header too large")
    return struct.pack("<Q",len(raw))+raw

def slab_size(o,width):
    # At most one MiB raw packed data; plus a source row and Python overhead.
    return max(1,CHUNK//(o*width))

def write_sidecar(src,out,entries):
    out.write(header(entries))
    for dtype,(o,i),at in entries.values():
        w=WIDTH[dtype];block=slab_size(o,w)
        for first in range(0,i,block):
            take=min(block,i-first);dest=bytearray(take*o*w)
            for j in range(o):
                row=exact(src,at+(j*i+first)*w,take*w);finite(row,dtype)
                # Strided byte assignment preserves every original bit.
                for b in range(w):
                    dest[j*w+b::o*w]=row[b::w]
            out.write(dest)

def verify_bytes(src,packed,entries):
    table=index(packed);need(set(table)==set(entries),"unexpected sidecar tensors")
    for name,(dtype,(o,i),at) in entries.items():
        pd,shape,p=table[name]
        need(pd==dtype and shape==[i,o],"packed descriptor differs")
        w=WIDTH[dtype];block=slab_size(o,w)
        for first in range(0,i,block):
            take=min(block,i-first);data=exact(packed,p+first*o*w,take*o*w)
            finite(data,dtype)
            # Independent gather: reconstruct each source row byte sequence
            # from feature-major bytes, rather than reusing the pack routine.
            for j in range(o):
                want=exact(src,at+(j*i+first)*w,take*w)
                got=b"".join(data[(k*o+j)*w:(k*o+j+1)*w] for k in range(take))
                need(got==want,"sidecar differs from original: "+name)

def report(src,packed,entries,before,other):
    verify_bytes(src,packed,entries)
    result=dict(schema="nex-feature-major/1",source_sha256=digest(src),
                sidecar_sha256=digest(packed),verified=True,
                tensors=[dict(name=k,dtype=d,oi=s,io=s[::-1]) for k,(d,s,_) in entries.items()])
    need(stamp(src)==before and stamp(packed)==other,"file changed during operation")
    return result

def run(mode,source,destination,names):
    with source.open("rb") as src:
        before=stamp(src);entries=selected(index(src),names)
        if mode=="verify":
            with destination.open("rb") as packed:
                need(stamp(packed)[:2]!=before[:2],"source and sidecar are the same file")
                return report(src,packed,entries,before,stamp(packed))
        need(mode=="pack","unknown operation")
        need(not destination.exists() and not destination.is_symlink(),"destination exists")
        fd,tmp=tempfile.mkstemp(dir=destination.parent,prefix=".nex-io-")
        try:
            with os.fdopen(fd,"w+b") as packed:
                write_sidecar(src,packed,entries);packed.flush();os.fsync(packed.fileno())
                result=report(src,packed,entries,before,stamp(packed))
            os.link(tmp,destination) # No overwrite, even for a dangling link.
            return result
        finally:os.unlink(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pack","verify"));p.add_argument("source",type=Path)
    p.add_argument("sidecar",type=Path);p.add_argument("names",nargs="+")
    a=p.parse_args()
    try:print(json.dumps(run(a.mode,a.source,a.sidecar,a.names),sort_keys=True))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,struct.error) as exc:
        p.exit(1,str(exc)+"\n")
if __name__=="__main__":main()
