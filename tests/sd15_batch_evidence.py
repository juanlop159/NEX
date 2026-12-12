"""Reconcile a completed batch report with its retained job, logs and media.

This detects inconsistent evidence, not maliciously regenerated evidence.
The caller still needs a trusted execution and a separate numerical oracle.
"""
import hashlib
import json
import pathlib
import re
import struct
import wave
from sd15_batch_audit import parse_batch_audit
from render_process import RSS_SCOPE

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def read_json(path):
    def unique(items):
        out={}
        for k,v in items:
            assert k not in out,"duplicate JSON field"
            out[k]=v
        return out
    def invalid(value):
        raise ValueError("nonfinite JSON constant: "+value)
    return json.loads(path.read_text(),object_pairs_hook=unique,parse_constant=invalid)

def same(a,b):
    # JSON equality without Python's True == 1 or int == float aliases.
    if type(a) is not type(b): return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

def check_audio(path,count,fps):
    assert type(count) is int and 2<=count<=120
    assert type(fps) is int and 4<=fps<=60 and 48000%fps==0
    samples=count*48000//fps
    with wave.open(str(path),"rb") as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(2,2,48000,samples)
        assert f.readframes(samples)==bytes(samples*4)

def chunks(data,start,end):
    while start<end:
        assert end-start>=8
        tag,size=struct.unpack_from("<4sI",data,start)
        body=start+8
        assert body+size+size%2<=end
        yield tag,body,size
        start=body+size+size%2
    assert start==end

def check_avi(path,count,fps,pcm=None):
    from sd15_sequence_audio import sample_count
    samples=sample_count(count,fps)
    if pcm is None: pcm=bytes(samples*4)
    assert len(pcm)==samples*4
    cursor=0
    data=path.read_bytes()
    assert len(data)>=12 and data[:4]==b"RIFF" and data[8:12]==b"AVI "
    assert struct.unpack_from("<I",data,4)[0]==len(data)-8
    movi=[(b,s) for t,b,s in chunks(data,12,len(data)) if t==b"LIST" and s>=4 and data[b:b+4]==b"movi"]
    assert len(movi)==1
    b,s=movi[0]
    packets=list(chunks(data,b+4,b+s))
    assert [t for t,_,_ in packets]==[b"00dc",b"01wb"]*count
    for t,b,s in packets:
        if t==b"00dc":
            assert s>=4 and data[b:b+2]==b"\xff\xd8" and data[b+s-2:b+s]==b"\xff\xd9"
        else:
            assert s==4*48000//fps and data[b:b+s]==pcm[cursor:cursor+s]
            cursor+=s
    assert cursor==len(pcm)

def verify(root,report):
    root=pathlib.Path(root)
    assert report.get("evidence_schema")=="nex-batch-evidence/1"
    identity=read_json(root/"identity.json")
    assert identity and all(k in report and same(v,report[k]) for k,v in identity.items())
    for key in ("source_commit","binary_sha256","weights","platform","phase","job","tracked_worktree_clean"):
        assert key in identity,key
    assert same(read_json(root/"sequence/sd15-transition.json"),report["job"])
    assert same(read_json(root/"timings.json"),report["timings"])
    found=[m for m in report["timings"] if m.get("kind")=="audited_batch"]
    assert len(found)==1
    metric=found[0]; label=metric["label"]
    assert re.fullmatch(r"sequence-[0-9]{2,3}",label)
    assert metric["status"]=="completed" and metric["peak_rss_scope"]==RSS_SCOPE
    log=root/(label+".stdout")
    assert digest(log)==metric["log_sha256"]
    observed=parse_batch_audit(log.read_text(),report["job"],report["manifest"])
    assert same(observed,report["batch_audit"])
    count=report["job"]["frames"]; fps=report["manifest"]["fps"]
    audio=root/"sequence/resonance.wav"
    avi=root/"sequence/sequence.avi"
    from sd15_sequence_audio import verify_manifest,verify_pcm
    verify_manifest(report["job"],report["manifest"])
    pcm=verify_pcm(audio,report["job"],fps)
    check_avi(avi,count,fps,pcm)
    assert type(report["manifest"]["audio_samples_per_channel"]) is int
    assert report["manifest"]["audio_samples_per_channel"]==count*48000//fps
    assert digest(avi)==report["avi_sha256"]
    assert digest(audio)==report["wav_sha256"]
    return dict(batch_log_sha256=digest(log),wav_sha256=digest(audio),avi_sha256=digest(avi))
