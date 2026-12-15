"""Report executor resources, never the end user's device or assumed GPU access."""
import os
from pathlib import Path
import platform
import shutil
import sys

def positive(text):
    try:
        n=int(text.strip())
        return n if n>0 else None
    except (ValueError,TypeError,AttributeError):return None

def read_text(path):
    try:
        with path.open("r",encoding="ascii") as f:return f.read(4096)
    except (OSError,UnicodeError):return ""

def minimum(*values):
    return min((v for v in values if v is not None),default=None)

def linux_memory(root=Path("/"),proc=Path("/proc")):
    # Host availability and accessible cgroup-v2 ancestor limits are separate.
    host=None
    for line in read_text(proc/"meminfo").splitlines():
        if line.startswith("MemAvailable:"):
            fields=line.split()
            if len(fields)==3 and fields[2]=="kB":
                n=positive(fields[1]);host=None if n is None else n*1024
    mount=root/"sys/fs/cgroup";relative=None
    for row in read_text(proc/"self/cgroup").splitlines():
        if row.startswith("0::"):
            rel=Path(row[3:].lstrip("/"))
            if ".." not in rel.parts:relative=rel
    headrooms=[];limits=[]
    if relative is not None:
        node=mount/relative
        # Some containers mount their own cgroup as the root.
        if not (node/"memory.max").is_file():node=mount
        while node==mount or mount in node.parents:
            cap=positive(read_text(node/"memory.max"))
            if cap is not None:
                limits.append(cap)
                current=read_text(node/"memory.current").strip()
                if current.isdecimal():headrooms.append(max(0,cap-int(current)))
            if node==mount:break
            node=node.parent
    return dict(host_available_bytes=host,cgroup_limit_bytes=minimum(*limits),
                cgroup_headroom_bytes=minimum(*headrooms),
                observed_available_bytes=minimum(host,*headrooms),
                scope="snapshot, accessible cgroup-v2 only; not a reservation")

def inventory(workspace):
    cpus=os.cpu_count()
    try:affinity=len(os.sched_getaffinity(0))
    except (AttributeError,OSError):affinity=None
    mem=linux_memory() if sys.platform.startswith("linux") else dict(
        host_available_bytes=None,cgroup_limit_bytes=None,cgroup_headroom_bytes=None,
        observed_available_bytes=None,scope="not measured on this platform")
    free=shutil.disk_usage(workspace).free
    return dict(system=platform.system(),arch=platform.machine(),python=platform.python_version(),
                logical_cpus=cpus,affinity_cpus=affinity,memory=mem,workspace_free_bytes=free,
                gpu=dict(availability="unverified",backend=None),
                scope="execution host only; no client-device assumptions; no GPU or provider entitlement inferred")
