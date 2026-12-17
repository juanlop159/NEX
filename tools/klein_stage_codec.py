"""Bounded, row-major binary64 stage transport, independent of NEX."""
import hashlib
import math
import os
import re
import struct

MAGIC=b"NEXF64L1"
HEADER=struct.Struct("<8sIIII")
NUMBER=re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
START=b"NEX-KLEIN-STAGE/1\n"
END=b"END NEX-KLEIN-STAGE/1\n"
MAX_VALUES=512*7680
MAX_LINE=131200
MAX_STDOUT=128*1024*1024

def need(ok,msg):
    if not ok:raise ValueError(msg)

def spec(job,stage,projected=False):
    need(type(projected) is bool,"invalid projected flag")
    k=job["klein"];v=job["vae"];steps=k["steps"]
    need(type(stage) is int and 0<=stage<=steps+1,"stage out of range")
    if stage==0:
        if projected:return (3,k["opts"][1],k["geometry"][2]*k["geometry"][3],0)
        return (1,k["opts"][1],k["geometry"][1],0)
    if stage<=steps:return (2,k["opts"][0],k["geometry"][0],stage)
    return None

def validate_spec(shape):
    kind,n,d,step=shape
    need(all(type(i) is int for i in shape),"noninteger tensor descriptor")
    need(1<=n<=1024 and 1<=d<=7680 and n*d<=MAX_VALUES,"tensor dimensions out of range")
    need((kind in (1,3) and step==0 and n<=512) or (kind==2 and 1<=step<=200 and d<=128),"invalid tensor kind/step")
    return n*d

def line(f):
    row=f.readline(MAX_LINE+1)
    need(0<len(row)<=MAX_LINE and row.endswith(b"\n"),"missing or oversized stage record")
    return row

def stream_to_tensor(stream,path,shape):
    count=validate_spec(shape);seen=0;h=hashlib.sha256()
    limit=stdout_limit(shape);consumed=0
    def bounded_line():
        nonlocal consumed
        row=line(stream);consumed+=len(row)
        need(consumed<=limit,"stage stdout exceeds byte budget")
        return row
    need(bounded_line()==START,"wrong stage start")
    head=HEADER.pack(MAGIC,*shape)
    with path.open("xb") as dst:
        dst.write(head);h.update(head)
        while True:
            row=bounded_line()
            if row==END:break
            need(row.startswith(b"[") and row.endswith(b"]\n"),"invalid stage array")
            # NEX prints space-separated arrays. No empty records or commas.
            tokens=row[1:-2].split()
            need(1<=len(tokens)<=4096 and seen+len(tokens)<=count,"invalid stage array length")
            need(all(NUMBER.fullmatch(t) and len(t)<=32 for t in tokens),"invalid numeric token")
            vals=[float(t) for t in tokens]
            need(all(math.isfinite(v) and abs(v)<=1e100 for v in vals),"nonfinite or out-of-range stage value")
            raw=struct.pack("<"+"d"*len(vals),*vals)
            dst.write(raw);h.update(raw);seen+=len(vals)
        need(seen==count and stream.read(1)==b"","wrong stage value count or trailing bytes")
        dst.flush();os.fsync(dst.fileno())
    return dict(kind="f64",bytes=HEADER.size+8*count,sha256=h.hexdigest(),shape=list(shape))

def inspect_tensor(path,shape):
    count=validate_spec(shape);size=HEADER.size+8*count
    need(path.is_file() and not path.is_symlink() and path.stat().st_size==size,"invalid stage file size/type")
    h=hashlib.sha256()
    with path.open("rb") as f:
        head=f.read(HEADER.size);need(head==HEADER.pack(MAGIC,*shape),"stage header differs");h.update(head)
        remaining=count
        while remaining:
            n=min(8192,remaining);raw=f.read(8*n);need(len(raw)==8*n,"short tensor read")
            need(all(math.isfinite(v) and abs(v)<=1e100 for (v,) in struct.iter_unpack("<d",raw)),"invalid tensor value")
            h.update(raw);remaining-=n
        need(f.read(1)==b"","trailing tensor bytes")
    return dict(kind="f64",bytes=size,sha256=h.hexdigest(),shape=list(shape))

def stdout_limit(shape):
    if shape is None:return 4096
    # Each accepted token has at most 32 bytes. A one-value record adds
    # brackets and newline (3 bytes); grouping tokens only reduces this.
    # Additional whitespace is permitted only inside the global cap.
    return min(MAX_STDOUT,35*validate_spec(shape)+len(START)+len(END)+4096)
