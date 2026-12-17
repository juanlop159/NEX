"""Conservative logical job-storage admission; not an OS disk quota."""
import os
import stat
from klein_stage_codec import HEADER, spec, stdout_limit, validate_spec

MAX_ENTRIES=16384
MAX_BUDGET=64*1024**3
METADATA=4*1024**2
STDERR=1024**2

def need(ok,message):
    if not ok:raise ValueError(message)

def usage(root):
    """Count regular file lengths and symlink text, never follow asset links."""
    total=0;entries=0;stack=[root]
    while stack:
        directory=stack.pop()
        with os.scandir(directory) as children:
            for child in children:
                entries+=1;need(entries<=MAX_ENTRIES,"job contains too many filesystem entries")
                s=child.stat(follow_symlinks=False)
                if stat.S_ISDIR(s.st_mode):stack.append(child.path)
                elif stat.S_ISREG(s.st_mode) or stat.S_ISLNK(s.st_mode):total+=s.st_size
                else:raise ValueError("unsupported job filesystem entry: "+child.name)
    return total,entries

def estimate(job,q,stage,projected=False):
    shape=spec(job,stage,projected)
    # The raw stream and committed tensor coexist. Decoder output is
    # copied into the commit directory while the original PNG remains.
    artifact=HEADER.size+8*validate_spec(shape) if shape else q["budget"]["max_png_bytes"]
    temporary=stdout_limit(shape)+STDERR+METADATA+artifact*(1 if shape else 2)
    return dict(stage=stage,artifact_bytes=artifact,stdout_bytes=stdout_limit(shape),
                stderr_bytes=STDERR,metadata_allowance_bytes=METADATA,
                stage_reservation_bytes=temporary)

def plan(root,job,q,stage,limit,projected=False):
    need(type(limit) is int and 1<=limit<=MAX_BUDGET,"invalid logical job byte budget")
    used,entries=usage(root)
    total=job["klein"]["steps"]+2
    need(type(stage) is int and 0<=stage<=total,"invalid committed prefix")
    stages=[estimate(job,q,i,projected) for i in range(stage,total)]
    next_bytes=stages[0]["stage_reservation_bytes"] if stages else 0
    remaining=sum(x["stage_reservation_bytes"] for x in stages)
    free=os.statvfs(root);available=free.f_bavail*free.f_frsize
    return dict(schema="nex-klein-storage-plan/1",used_logical_bytes=used,entries=entries,
                limit_bytes=limit,available_filesystem_bytes=available,next_stage=stage if stages else None,
                next_stage_reservation_bytes=next_bytes,remaining_success_reservation_bytes=remaining,
                next_stage_admitted=used+next_bytes<=limit and next_bytes<=available,
                remaining_success_admitted=used+remaining<=limit and remaining<=available,
                stages=stages,scope="logical files and conservative expected writes; no OS quota or hostile writer guarantee")
