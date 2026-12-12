"""Standalone and integrated no-weight physical soundtrack regression."""
import argparse
import copy
import json
import math
import pathlib
import struct
import subprocess
import tempfile
from sd15_sequence_audio import plan,reference,verify_manifest,verify_pcm,sample_count,events_for
from sd15_string_design import compile_designs
from sd15_audio_room import apply as room_apply
from sd15_batch_evidence import check_avi

ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_audio_plan.nex"
DESIGN=ROOT/"tools/creator_string_design.nex"
FIXTURE=ROOT/"tests/sd_sequence_audio_fixture.nex"
TRANSITION=ROOT/"tools/creator_sd15_transition.nex"

def refuse(fn):
    try: fn()
    except (AssertionError,KeyError): return
    raise AssertionError("invalid audio contract accepted")

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path)
    ap.add_argument("--standalone-only",action="store_true")
    a=ap.parse_args()
    first=[0,8000,440000,14000,0,300,3000,6,64,1000]
    second=[8000,10000,660000,16000,128,200,4000,5,71,800]
    fixed=dict(frames=5,audio_fps=12,audio_events=[first,second])
    spec=[0,16000,650000,600,7850,200000,0,220000,10000,200000,15000,-64,3000,8,64]
    physical=dict(frames=5,audio_fps=12,audio_string_designs=[spec])
    events,reports=compile_designs([spec])
    assert events[0][2]==220000 and reports[0]["tension_mn"]==181519
    explicit=dict(frames=5,audio_fps=12,audio_events=events)
    assert reference(physical)==reference(explicit)
    reflected=dict(physical,audio_room_taps=[[200,8192,1],[1400,-4096,0]])
    assert room_apply([1.,0.,0.,0.,0.,0.],[[1,16384,1]])==[1.,0.,0.,16384/32767,0.,0.]
    assert plan(reflected)["audio_room_sample_pairs"]==38400
    for fps in range(4,61):
        if 48000%fps==0:
            assert sample_count(min(120,10*fps),fps)==min(120,10*fps)*48000//fps
    hot=[0,2000,440000,32767,-256,0,100,12,128,50]
    cases=[fixed,physical,explicit,reflected,
           dict(fixed,audio_events=[]),dict(fixed,audio_events=[hot]*4),
           dict(fixed,audio_events=[[10,1000,12000000,32767,256,20000,1000,32,128,50]])]
    invalid=[dict(fixed,audio_fps=13),dict(fixed,audio_events=[first]*33),
             dict(fixed,audio_events=[[-1,*first[1:]]]),
             dict(fixed,audio_events=[[0,20001,*first[2:]]]),
             dict(fixed,audio_events=[[0,1000,0,*first[3:]]]),
             dict(fixed,audio_events=[[0,1000,440000,32768,*first[4:]]]),
             dict(fixed,audio_events=[[0,1000,440000,14000,257,*first[5:]]]),
             dict(fixed,audio_events=[first[:-1]]),
             dict(fixed,audio_string_designs=[spec]),dict(physical,audio_string_designs=[[0,*spec[1:6],1000,*spec[7:]]]),
             dict(fixed,audio_room_taps=[[0,100,0]]),
             dict(fixed,audio_room_taps=[[200,100,0],[200,100,1]]),
             dict(fixed,audio_room_taps=[[200,16384,0],[400,16384,1]]),
             dict(fixed,audio_room_taps=[[200,100,2]]),
             dict(frames=5,audio_room_taps=[[200,100,0]])]
    for j in invalid: refuse(lambda:plan(j))
    refuse(lambda:plan(dict(fixed,audio_events=[[0,1000,440000,True,*first[4:]]])))
    refuse(lambda:plan(dict(fixed,audio_room_taps=[[200,100,True]])))
    refuse(lambda:plan(dict(frames=120,audio_fps=12,audio_events=[[0,480000,20000,10000,0,0,1000,32,64,100]])))
    print("PASS audio admission: 7 valid cases, 18 invalid host contracts",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    values=0; max_error=0.0; manifests=0
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,capture_output=True,text=True,timeout=300)
        def write(j): (d/"audio-plan.json").write_text(json.dumps(j))
        reference_bytes={}
        for backend in ("run","interpret"):
            for index,j in enumerate(cases):
                write(j)
                wav=d/"resonance.wav"; wav.unlink(missing_ok=True)
                r=run(backend,TOOL,-1); assert r.returncode==0,(backend,r.stderr)
                m=json.loads(r.stdout); verify_manifest(j,m)
                assert m["audio_samples_per_channel"]==sample_count(j["frames"],j["audio_fps"])
                assert not wav.exists()
                r=run(backend,TOOL,0); assert r.returncode==0,(backend,r.stderr)
                assert json.loads(r.stdout)==m
                raw=verify_pcm(wav,j,j["audio_fps"])
                v=reference(j); values+=len(v); manifests+=1
                max_error=max(max_error,max(abs(x-v0*32767) for (x,),v0 in zip(struct.iter_unpack("<h",raw),v)))
                if index in reference_bytes: assert reference_bytes[index]==raw
                else: reference_bytes[index]=raw
                if index==2: assert raw==reference_bytes[1]
                if index==4: assert raw==bytes(len(raw))
                if index==5: assert 31000<max(abs(x) for (x,) in struct.iter_unpack("<h",raw))<=31130
            for j in invalid:
                write(j); (d/"resonance.wav").unlink(missing_ok=True)
                r=run(backend,TOOL,-1); assert r.returncode!=0 and not r.stdout and not (d/"resonance.wav").exists()
            (d/"string-design.json").write_text(json.dumps(physical))
            r=run(backend,DESIGN); assert r.returncode==0,r.stderr
            m=json.loads(r.stdout); assert m["audio_events"]==events
            for key,v in reports[0].items(): assert math.isclose(m["physical"][0][key],v,rel_tol=1e-12,abs_tol=1e-12)
        print(f"PASS standalone NEX audio: {manifests} matched render plans, {values} PCM values, max {max_error:.9f} LSB, 30 NEX refusals",flush=True)
        write(reflected)
        r=run("run",TOOL,0); assert r.returncode==0,r.stderr
        pcm=verify_pcm(d/"resonance.wav",reflected,12)
        r=run("run",FIXTURE,8); assert r.returncode==0,r.stderr
        r=subprocess.run([str(exe),"movie",".","12","5","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        check_avi(d/"sequence.avi",5,12,pcm)
        wrong=bytearray(pcm); wrong[8]^=1
        refuse(lambda:check_avi(d/"sequence.avi",5,12,wrong))
        print("PASS actual NEX AVI: all 80000 PCM bytes preserved; changed PCM refused",flush=True)
        if a.standalone_only: return
        job=dict(reflected,seed=17,end_seed=73,steps=2,guidance=1,latent_side=8,
                 positive_ids=[49406,3306,49407],negative_ids=[49406,49407])
        (d/"sd15-transition.json").write_text(json.dumps(job))
        (d/"resonance.wav").unlink()
        r=run("run",FIXTURE,64); assert r.returncode==0,r.stderr
        for backend in ("run","interpret"):
            (d/"resonance.wav").unlink(missing_ok=True)
            r=run(backend,TRANSITION,-2,12); assert r.returncode==0,r.stderr
            m=json.loads(r.stdout); verify_manifest(job,m)
            assert not (d/"resonance.wav").exists()
            r=run(backend,TRANSITION,4,24)
            assert r.returncode!=0 and not r.stdout and not (d/"resonance.wav").exists()
            r=run(backend,TRANSITION,4,12); assert r.returncode==0,r.stderr
            assert json.loads(r.stdout)==m and verify_pcm(d/"resonance.wav",job,12)==pcm
        print("PASS integrated no-weight finalization: two exact soundtracks, two FPS mismatch refusals")
if __name__=="__main__": main()
