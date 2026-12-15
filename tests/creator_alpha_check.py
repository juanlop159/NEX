"""Network-free gallery test using the real launcher, checkpoints and synthetic NEX stream."""
import io,json,pathlib,struct,sys,tempfile,zlib
from types import SimpleNamespace
from unittest.mock import patch
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import vision
import creator_alpha
from vision_io import Stream,canonical,sha
from creator_alpha_plan import project,job_bytes,PRESETS
from creator_alpha import render,inspect
from creator_alpha_motion import camera_plan

def refused(fn,*args):
    try:fn(*args)
    except (ValueError,TypeError,KeyError,OSError):return
    raise AssertionError("expected refusal")

def png(w,h):
    def chunk(tag,b):return struct.pack(">I",len(b))+tag+b+struct.pack(">I",zlib.crc32(tag+b))
    pixels=b"".join(b"\0"+bytes(v for x in range(w) for v in (x%256,y%256,(x+y)%256)) for y in range(h))
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+chunk(b"IDAT",zlib.compress(pixels))+chunk(b"IEND",b"")

def fake_execute(host,tool,args,work,logs,label,consume):
    if label=="tokens":
        ids="49406\n10\n"+"49407\n"*75
        return consume(Stream(io.BytesIO((ids*2).encode()),io.BytesIO())),{}
    first,end,audit=args
    assert not audit
    j=json.loads((work/"vision.json").read_bytes())
    size=j["width"]*j["height"]//16
    data="NEX-VISION/1\n"
    for i in range(first,end):
        data+=f"STEP {i}\nLATENT\n["+" ".join([str(float(i))]*size)+"]\nCOMMIT\n"
    if end==j["steps"]:
        (work/"sd15.png").write_bytes(png(j["width"],j["height"]));data+="IMAGE\n"
    data+="END NEX-VISION/1\n"
    return consume(Stream(io.BytesIO(data.encode()),io.BytesIO())),{}

def fixture(root,*,steps=32,variants=2):
    job=dict(schema="nex-creator-alpha/1",prompt="A red fox in snow.",negative="",preset="draft",seeds=[17,73])
    raw=canonical(job)+b"\n";spec=project(raw)
    binary=root/"fake-host";binary.write_bytes(b"host")
    for name in ("weight","vocab"):(root/name).write_bytes(b"asset")
    a=SimpleNamespace(out=root/"gallery",nex=binary,weights=root,tokenizer=root,resume=False,audit=False,max_steps=steps,variants=variants)
    return job,raw,spec,a

def fake_assets():
    from contextlib import ExitStack
    stack=ExitStack()
    stack.enter_context(patch.object(creator_alpha,"require_capabilities",return_value={"available":True}))
    stack.enter_context(patch.multiple(vision,WEIGHTS={"weight":sha(b"asset")},TOKENIZER={"vocab":sha(b"asset")},execute=fake_execute))
    return stack

def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);job,raw,spec,a=fixture(root,steps=1,variants=1)
        assert spec["total_unet_calls"]==48 and spec["kind"]=="neural-still"
        for preset,(w,h,n,g) in PRESETS.items():
            q=project(canonical(dict(job,preset=preset)))
            assert [v["job"]["seed"] for v in q["variants"]]==[17,73]
            assert q["total_unet_calls"]==4*n
            for row in q["variants"]:
                assert sha(job_bytes(row))==row["job_sha256"] and (row["job"]["width"],row["job"]["height"])==(w,h)
                c=camera_plan(row,"drift",4,24);assert c["frames"]==96 and c["foreground"]==0
        for change in (dict(seeds=[]),dict(seeds=[1,1]),dict(seeds=[True]),dict(seeds=[0]),dict(seeds=[1,2,3,4,5]),dict(preset="unknown"),dict(prompt=""),dict(prompt="niño"),dict(extra=1)):
            refused(project,canonical(dict(job,**change)))
        refused(project,b'{"schema":"nex-creator-alpha/1",'+raw[1:])
        with fake_assets(),patch.object(vision,"emit"):
            s=render(a,raw,spec);assert [(r["status"],r["committed"]) for r in s["variants"]]==[("paused",1),("pending",0)]
            step=a.out/"image-01"/"step-001.json";frozen=(step.read_bytes(),step.stat().st_ino)
            a.resume=True
            refused(render,a,raw+b"\n",project(raw+b"\n"))
            a.nex.write_bytes(b"changed");refused(render,a,raw,spec);a.nex.write_bytes(b"host")
            a.audit=True;refused(render,a,raw,spec);a.audit=False
            a.max_steps=32;s=render(a,raw,spec)
            assert [(r["status"],r["committed"]) for r in s["variants"]]==[("rendered",12),("pending",0)]
            assert (step.read_bytes(),step.stat().st_ino)==frozen
            s=render(a,raw,spec);assert s["all_rendered"]
            assert render(a,raw,spec)==s
            image=a.out/"image-01"/"sd15.png";prior=image.read_bytes()
            image.write_bytes(prior[:-1]);refused(inspect,a.out,spec);image.write_bytes(prior)
            p=a.out/"image-02"/"input.json";old=p.read_bytes()
            obj=json.loads(old);obj["audit"]=True;p.write_bytes(canonical(obj)+b"\n")
            refused(inspect,a.out,spec);p.write_bytes(old)
            assert inspect(a.out,spec)==s
    print("PASS creator alpha: four presets, strict plan, synthetic real-launcher pause/resume, gallery identity and PNG mutation refusal")
if __name__=="__main__":main()
