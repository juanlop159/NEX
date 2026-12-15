"""Worker contract: real process budgets, resource snapshots and synthetic creator jobs."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import creator_worker as worker
import creator_agent as agent
import creator_artifact_verify as client
import vision
from creator_worker_process import invoke
from creator_worker_resources import linux_memory
from creator_alpha_check import fixture,fake_assets,refused
from vision_io import canonical,identity,sha

def resources(root):
    proc=root/"proc";proc.mkdir()
    (proc/"meminfo").write_text("MemAvailable: 10000 kB\n")
    (proc/"self").mkdir();(proc/"self/cgroup").write_text("0::/a/b\n")
    mount=root/"sys/fs/cgroup";leaf=mount/"a/b";leaf.mkdir(parents=True)
    for node,cap,used in ((mount,"max","0"),(mount/"a","8000","7000"),(leaf,"5000","4000")):
        (node/"memory.max").write_text(cap);(node/"memory.current").write_text(used)
    r=linux_memory(root,proc)
    assert r["host_available_bytes"]==10240000 and r["cgroup_limit_bytes"]==5000
    assert r["observed_available_bytes"]==1000
    (leaf/"memory.current").write_text("6000")
    assert linux_memory(root,proc)["observed_available_bytes"]==0

def processes(root):
    def run(code,seconds=3,limit=4096):
        return invoke([sys.executable,"-c",code],root,seconds,limit)
    r=run("print('ready')");assert r["stdout"]==b"ready\n" and r["exit_code"]==0
    r=run("import sys; print('oops',file=sys.stderr);sys.exit(7)")
    assert r["exit_code"]==7 and r["stderr"]==b"oops\n"
    r=run("import time;time.sleep(10)",1);assert r["reason"]=="wall-budget" and r["exit_code"]!=0
    r=run("print('x'*100000)",3,1024)
    assert r["reason"]=="output-budget" and len(r["stdout"])+len(r["stderr"])<=1024
    # A descendant holding the pipe open must not extend the call indefinitely.
    r=run("import subprocess,sys;subprocess.Popen([sys.executable,'-c','import time;time.sleep(10)'])",1)
    assert r["reason"]=="wall-budget" and r["seconds"]<5

def jobs(root):
    _,_,_,args=fixture(root)
    req=dict(schema=agent.SCHEMA,kind="image",prompt="A red fox in snow.",negative="",preset="smoke",seeds=[17])
    q=dict(schema=worker.SCHEMA,job="fox",request=req,
           budget=dict(wall_seconds_per_call=30,max_matrix_mac=10**18,max_png_bytes=2*1024*1024))
    raw=canonical(q);w=worker.Worker(root,args.nex,args.weights,args.tokenizer)
    assert not w.capabilities()["render_enabled"]
    for bad in (dict(q,job="../outside"),dict(q,client_device="anything"),
                dict(q,budget=dict(q["budget"],max_matrix_mac=1)),
                dict(q,budget=dict(q["budget"],wall_seconds_per_call=True)),
                dict(q,request=dict(req,kind="learned-video"))):
        refused(w.submit,canonical(bad))
    (root/"escape").symlink_to(root);refused(w.submit,canonical(dict(q,job="escape")))
    r=w.submit(raw);assert r["state"]=="planned";refused(w.submit,raw)
    assert w.operate("fox","status")["state"]=="planned"
    refused(w.operate,"fox","advance")
    w.allow_render=True;refused(w.operate,"fox","advance")
    def fake_child(command,cwd,seconds):
        mode=command[3]
        assert command[:2]==[sys.executable,"-B"] and seconds==30
        gallery=cwd/"gallery"
        if mode=="probe":
            r=dict(project_sha256=agent.compile_request(canonical(req))[1]["project_sha256"],
                   inference_capabilities={"available":True},runtime=identity(args.nex,vision.ENTRIES),
                   weights=vision.WEIGHTS,tokenizer=vision.TOKENIZER,inference_executed=False)
            event="probe"
        elif mode=="status":
            r=agent.status_request(gallery);event="gallery_status"
        else:
            a=SimpleNamespace(out=gallery,nex=args.nex,weights=args.weights,tokenizer=args.tokenizer,
                              resume="--resume" in command,audit=False,max_steps=1,variants=1)
            r=agent.render_request(canonical(req),a);event="gallery_status"
        return dict(exit_code=0,reason=None,seconds=.01,stdout=canonical(dict(event=event,**r))+b"\n",stderr=b"")
    with fake_assets(),patch.object(vision,"emit"),patch.object(worker,"invoke",side_effect=fake_child):
        assert w.operate("fox","probe")["state"]=="verified"
        args.nex.write_bytes(b"changed");refused(w.operate,"fox","advance");args.nex.write_bytes(b"host")
        r=w.operate("fox","advance");assert r["result"]["variants"][0]["status"]=="paused"
        refused(w.export,"fox","image-01")
        assert w.operate("fox","advance")["result"]["all_rendered"]
        r=w.export("fox","image-01");assert r==w.export("fox","image-01")
        p=root/"fox"/r["relative_path"];receipt=p.with_suffix(".json")
        assert client.verify(receipt,p)["verified"]
        # An ordinary client needs only the artifact and receipt.
        import shutil
        other=root/"client";other.mkdir();shutil.copyfile(p,other/"output.png");shutil.copyfile(receipt,other/"receipt.json")
        q=client.verify(other/"receipt.json",other/"output.png");assert q["sha256"]==r["sha256"]
        (other/"output.png").write_bytes(b"modified");refused(client.verify,other/"receipt.json",other/"output.png")
        old=p.read_bytes();p.write_bytes(b"modified");refused(w.export,"fox","image-01");p.write_bytes(old)
        refused(w.export,"fox","../image-01")
    with patch.object(worker,"invoke",return_value=dict(exit_code=-9,reason="wall-budget",seconds=30,stdout=b"",stderr=b"")):
        assert w.operate("fox","advance")["state"]=="interrupted"

def cli(root):
    # A fresh process and different working directory, no runtime/assets configured.
    command=[sys.executable,"-B",str(ROOT/"tools/creator_worker.py"),"--workspace",str(root)]
    def call(*args,ok=True):
        q=subprocess.run(command+list(args),cwd=root,capture_output=True,timeout=30)
        if not ok:
            assert q.returncode!=0
            return
        assert q.returncode==0,q.stderr
        return json.loads(q.stdout)
    c=call("capabilities")
    assert not c["configured_runtime"] and not c["configured_assets"] and not c["render_enabled"]
    r=call("submit",str(ROOT/"examples/creator/worker-smoke.json"))
    assert r["state"]=="planned" and r["plan"]["purpose"]=="integration-only"
    assert call("status","fox-in-snow")["state"]=="planned"
    call("advance","fox-in-snow",ok=False)
    call("probe","fox-in-snow",ok=False)
    call("submit",str(ROOT/"examples/creator/worker-smoke.json"),ok=False)
    assert not (root/"fox-in-snow/gallery").exists()

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:resources(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:processes(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:jobs(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:cli(Path(tmp))
    print("PASS worker resources, real child budgets, synthetic generation and independent client artifact verification")
if __name__=="__main__":main()
