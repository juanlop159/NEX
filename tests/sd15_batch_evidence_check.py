"""Synthetic files exercise evidence reconciliation without NEX or weights."""
import copy
import json
import pathlib
import struct
import tempfile
import wave
from sd15_batch_evidence import verify,digest,read_json
from render_process import RSS_SCOPE
from sd15_batch_audit import parse_batch_audit

def chunk(tag,body):
    return tag+struct.pack("<I",len(body))+body+bytes(len(body)%2)

def main():
    if not __debug__: raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp); d=root/"sequence"; d.mkdir()
        def save(path,data): path.write_text(json.dumps(data))
        job=dict(frames=3,kv_cache_bytes=1024,kv_across_frames=1)
        plan=dict(frames=3,fps=12,audio_samples_per_channel=12000,unet_calls=2,
                  sequence_unet_calls=6,planned_kv_pairs=1,planned_extra_avoided_kv_pairs=2)
        identity=dict(source_commit="synthetic",binary_sha256="synthetic",weights={},
                      platform="fixture",phase="batch",job=job,tracked_worktree_clean=True)
        save(root/"identity.json",identity); save(d/"sd15-transition.json",job)
        log=root/"sequence-01.stdout"
        log.write_text("NEX-BATCH-AUDIT/1\nFRAME 0 1 0 1\nFRAME 1 1 1 1\nFRAME 2 1 1 1\nTOTAL 3 2\n"+json.dumps(plan)+"\n")
        timings=[dict(kind="audited_batch",label="sequence-01",status="completed",
                      peak_rss_scope=RSS_SCOPE,log_sha256=digest(log))]
        save(root/"timings.json",timings)
        audio=d/"resonance.wav"
        with wave.open(str(audio),"wb") as w:
            w.setparams((2,2,48000,0,"NONE","not compressed")); w.writeframes(bytes(48000))
        avi=d/"sequence.avi"
        # Marker-only JPEG packets: structural fixture, NOT decoded images.
        movi=b"movi"+(chunk(b"00dc",b"\xff\xd8\xff\xd9")+chunk(b"01wb",bytes(16000)))*3
        avi.write_bytes(chunk(b"RIFF",b"AVI "+chunk(b"LIST",movi)))
        report=dict(**identity,evidence_schema="nex-batch-evidence/1",manifest=plan,timings=timings,
                    batch_audit=parse_batch_audit(log.read_text(),job,plan),
                    avi_sha256=digest(avi),wav_sha256=digest(audio))
        assert verify(root,report)==dict(batch_log_sha256=digest(log),wav_sha256=digest(audio),avi_sha256=digest(avi))
        def refuse(action):
            try: action()
            except (AssertionError,ValueError,KeyError,struct.error,wave.Error): return
            raise AssertionError("invalid evidence accepted")
        for path in (root/"identity.json",d/"sd15-transition.json",root/"timings.json",log,audio,avi):
            before=path.read_bytes()
            path.write_bytes(before+b"x")
            refuse(lambda:verify(root,report))
            path.write_bytes(before)
        for key in ("evidence_schema","wav_sha256"):
            bad=copy.deepcopy(report); del bad[key]
            refuse(lambda:verify(root,bad))
        bad=copy.deepcopy(report); del bad["timings"][0]["log_sha256"]
        save(root/"timings.json",bad["timings"])
        refuse(lambda:verify(root,bad))
        save(root/"timings.json",timings)
        bad=copy.deepcopy(report); bad["batch_audit"]["frames"][1]["evaluated"]=1
        refuse(lambda:verify(root,bad))
        bad=copy.deepcopy(report); bad["manifest"]["audio_samples_per_channel"]=11999
        refuse(lambda:verify(root,bad))
        # Recompute stored hash after invalid JPEG framing: structural gate
        # must fail independently of the checksum.
        before=avi.read_bytes()
        avi.write_bytes(before.replace(b"\xff\xd8\xff\xd9",b"abcd",1))
        bad=copy.deepcopy(report); bad["avi_sha256"]=digest(avi)
        refuse(lambda:verify(root,bad)); avi.write_bytes(before)
        duplicate=root/"duplicate.json"; duplicate.write_text('{"x":1,"x":2}')
        refuse(lambda:read_json(duplicate))
        duplicate.write_text('{"x":NaN}')
        refuse(lambda:read_json(duplicate))
        # Synthetic analytical audio fixture, not a model render.
        from sd15_sequence_audio import plan as audio_plan,reference
        job=dict(job,audio_fps=12,audio_events=[[0,2000,440000,14000,0,0,2000,4,64,500]])
        plan=dict(plan,**audio_plan(job)); identity=dict(identity,job=job)
        save(root/"identity.json",identity); save(d/"sd15-transition.json",job)
        log.write_text("NEX-BATCH-AUDIT/1\nFRAME 0 1 0 1\nFRAME 1 1 1 1\nFRAME 2 1 1 1\nTOTAL 3 2\n"+json.dumps(plan)+"\n")
        timings[0]["log_sha256"]=digest(log); save(root/"timings.json",timings)
        raw=b"".join(struct.pack("<h",round(v*32767)) for v in reference(job))
        def write_audio(pcm):
            with wave.open(str(audio),"wb") as w:
                w.setparams((2,2,48000,0,"NONE","not compressed")); w.writeframes(pcm)
        def write_avi(pcm):
            movi=b"movi"+b"".join(chunk(b"00dc",b"\xff\xd8\xff\xd9")+chunk(b"01wb",pcm[i:i+16000]) for i in range(0,len(pcm),16000))
            avi.write_bytes(chunk(b"RIFF",b"AVI "+chunk(b"LIST",movi)))
        write_audio(raw); write_avi(raw)
        report=dict(**identity,evidence_schema="nex-batch-evidence/1",manifest=plan,timings=timings,
                    batch_audit=parse_batch_audit(log.read_text(),job,plan),
                    avi_sha256=digest(avi),wav_sha256=digest(audio))
        verify(root,report)
        changed=bytearray(raw); changed[100:102]=struct.pack("<h",30000)
        write_avi(changed); bad=dict(report,avi_sha256=digest(avi))
        refuse(lambda:verify(root,bad))
        write_audio(changed); bad=dict(bad,wav_sha256=digest(audio))
        refuse(lambda:verify(root,bad))
    print("PASS batch evidence: two structural fixtures, sixteen inconsistent-evidence refusals")
if __name__=="__main__": main()
