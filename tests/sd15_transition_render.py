"""Opt-in real-weight sequence gate: actual NEX PNGs and AVI, no external generation.
The independent PyTorch image oracle is separate. This tests batch/single-frame
identity and muxing, not semantic quality or a learned temporal architecture.
"""
import argparse
import hashlib
import json
import os
import pathlib
import struct
import subprocess
import wave

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/creator_sd15_transition.nex"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def chunks(data, start, end):
    while start < end:
        tag, size = struct.unpack_from("<4sI", data, start)
        body = start + 8
        assert body + size <= end
        yield tag, body, size
        start = body + size + size % 2
    assert start == end

def main():
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    from sd15_creator_resume import CLIP_SHA, UNET_SHA, DECODER_SHA
    from nexvm_native import png_pixels
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("nex","clip","unet","decoder","out"):
        ap.add_argument("--"+key, type=pathlib.Path, required=True)
    ap.add_argument("--timeout", type=int, default=14400)
    a = ap.parse_args()
    assert a.timeout > 0
    exe = a.nex.resolve(strict=True)
    paths = [(a.clip.resolve(strict=True), CLIP_SHA, "clip-sd15.safetensors"),
             (a.unet.resolve(strict=True), UNET_SHA, "sd15-unet.safetensors"),
             (a.decoder.resolve(strict=True), DECODER_SHA, "taesd_decoder.safetensors")]
    for p, h, _ in paths:
        assert sha(p)==h, p
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    job = dict(seed=17,end_seed=73,frames=3,steps=2,guidance=1,latent_side=8,
               positive_ids=[49406,3306,1002,49407],negative_ids=[49406,49407])
    def setup(name):
        d=out/name
        d.mkdir()
        for p,_,target in paths:
            (d/target).symlink_to(p)
        (d/"sd15-transition.json").write_text(json.dumps(job))
        return d
    def run(d, *args):
        r=subprocess.run([str(exe),*map(str,args)],cwd=d,env=dict(os.environ,NEX_NO_UPDATE="1"),
                         text=True,capture_output=True,timeout=a.timeout)
        assert r.returncode==0,r.stderr
        return r.stdout
    d=setup("sequence")
    planned=json.loads(run(d,"run",TOOL,-2,12))
    assert json.loads(run(d,"run",TOOL,3,12))==planned
    frames=sorted(d.glob("frame_*.png"))
    assert [p.name for p in frames]==["frame_000.png","frame_001.png","frame_002.png"]
    # One matched single-frame render for each position, including the bridge.
    hashes=[]
    for i,p in enumerate(frames):
        single=setup("single-"+str(i))
        run(single,"run",TOOL,0,i)
        got=png_pixels(p.read_bytes())
        assert got[:2]==(64,64) and got==png_pixels((single/"transition.png").read_bytes())
        hashes.append(sha(p))
    with wave.open(str(d/"resonance.wav"),"rb") as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(2,2,48000,12000)
        assert f.readframes(12000)==bytes(48000)
    run(d,"movie",".",12,3,"sequence.avi")
    avi=(d/"sequence.avi").read_bytes()
    assert avi[:4]==b"RIFF" and avi[8:12]==b"AVI " and struct.unpack_from("<I",avi,4)[0]==len(avi)-8
    movi=[(b,s) for t,b,s in chunks(avi,12,len(avi)) if t==b"LIST" and avi[b:b+4]==b"movi"]
    assert len(movi)==1
    b,s=movi[0]
    packets=list(chunks(avi,b+4,b+s))
    assert [t for t,_,_ in packets]==[b"00dc",b"01wb"]*3
    assert all(s==16000 and avi[b:b+s]==bytes(s) for t,b,s in packets if t==b"01wb")
    report=dict(status="pass",scope="batch/single RGB identity and synchronized AVI; no perceptual quality claim",
                source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                binary_sha256=sha(exe),weights={target:h for _,h,target in paths},job=job,
                manifest=planned,frame_sha256=hashes,avi_sha256=sha(d/"sequence.avi"))
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
