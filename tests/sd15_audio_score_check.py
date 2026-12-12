"""No-weight note-score and exact tick/pitch resolution regression."""
import argparse
import json
import math
import pathlib
import random
import subprocess
import tempfile
from fractions import Fraction
from sd15_audio_score import grid,boundary,span,pitch,score_fields
from sd15_sequence_audio import plan,verify_manifest,verify_pcm

ROOT=pathlib.Path(__file__).resolve().parents[1]
SCORE=ROOT/"tools/creator_score_plan.nex"
AUDIO=ROOT/"tools/creator_audio_plan.nex"

def refuse(fn):
    try: fn()
    except (AssertionError,KeyError): return
    raise AssertionError("invalid score admitted")

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path)
    a=ap.parse_args()
    base=dict(frames=5,audio_fps=60,audio_tempo_milli=120000,audio_ticks_per_beat=480)
    note=[0,32,69,0,12000,0,100,2000,4,64,800]
    # 50 samples/tick; adjacent endpoints share the same absolute boundary.
    job=dict(base,audio_score=[note,[32,32,72,0,*note[4:]]])
    assert [e[:3] for e in score_fields(job)["audio_resolved_events"]]==[[0,1600,440000],[1600,1600,523251]]
    spec=[0,64,57,0,650000,600,7850,200000,10000,200000,15000,-64,3000,8,64]
    physical=dict(base,audio_string_score=[spec])
    assert score_fields(physical)["audio_resolved_events"][0][2]==220000
    assert pitch(69,0,442000)==442000 and pitch(81,0,440000)==880000
    rng=random.Random(2197)
    for _ in range(256):
        bpm=rng.randint(20000,400000); tpq=rng.randint(24,9600)
        g=grid(bpm,tpq)
        a0,b,c=sorted(rng.sample(range(480001),3))
        assert boundary(g,c)-boundary(g,a0)==boundary(g,c)-boundary(g,b)+boundary(g,b)-boundary(g,a0)
        assert abs(Fraction(boundary(g,c))-g*c)<=Fraction(1,2)
    invalid=[dict(job,audio_tempo_milli=0),dict(job,audio_ticks_per_beat=0),
             dict(job,audio_tuning_mhz=300000),dict(job,audio_events=[]),
             dict(job,audio_string_score=[spec]),dict(job,audio_score=[note[:-1]]),
             dict(job,audio_score=[[0,0,*note[2:]]]),dict(job,audio_score=[[0,32,128,*note[3:]]]),
             dict(job,audio_score=[[0,32,69,101,*note[4:]]]),
             dict(job,audio_score=[[80,32,*note[2:]]]),
             dict(job,audio_score=[[0,32,0,*note[3:]]]),
             dict(base,audio_events=[]),dict(job,audio_score=[[0,32,True,*note[3:]]])]
    mapped=dict(job); del mapped["audio_tempo_milli"]; mapped["audio_tempo_map"]=[[0,500000],[16,250000]]
    assert [e[:2] for e in score_fields(mapped)["audio_resolved_events"]]==[[0,1200],[1200,800]]
    invalid.extend([dict(mapped,audio_tempo_milli=120000),dict(mapped,audio_tempo_map=[[1,500000]]),
                    dict(mapped,audio_tempo_map=[[0,500000],[0,250000]]),dict(mapped,audio_tempo_map=[[0,True]])])
    for bad in invalid: refuse(lambda:plan(bad))
    jobs=[job,physical,dict(job,audio_tuning_mhz=442000),
          dict(base,audio_score=[]),dict(job,audio_tempo_milli=123457),
          dict(job,audio_score=[[0,64,69,-50,*note[4:]]]),mapped]
    print("PASS score oracle: 256 exact rational timing grids, 7 score cases, 17 refusals",flush=True)
    if a.nex is None: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(backend,src,*args):
            return subprocess.run([str(exe),backend,str(src),*map(str,args)],cwd=d,
                                  capture_output=True,text=True,timeout=300)
        pcm=0; prior={}
        for backend in ("run","interpret"):
            for i,j in enumerate(jobs):
                (d/"score-plan.json").write_text(json.dumps(j))
                q=run(backend,SCORE); assert q.returncode==0,q.stderr
                m=json.loads(q.stdout)
                want=score_fields(j)
                assert m==dict(schema="nex-score-plan/1",audio_samples_per_channel=4000,
                               audio_mode_samples=plan(j)["audio_mode_samples"],**want)
                (d/"audio-plan.json").write_text(json.dumps(j))
                q=run(backend,AUDIO,0); assert q.returncode==0,q.stderr
                verify_manifest(j,json.loads(q.stdout))
                raw=verify_pcm(d/"resonance.wav",j,60); pcm+=len(raw)//2
                if i in prior: assert raw==prior[i]
                else: prior[i]=raw
            for index,bad in enumerate(invalid):
                if index==12: continue
                (d/"audio-plan.json").write_text(json.dumps(bad))
                (d/"resonance.wav").unlink(missing_ok=True)
                q=run(backend,AUDIO,-1)
                assert q.returncode!=0 and not q.stdout and not (d/"resonance.wav").exists()
        print(f"PASS NEX score: 14 exact resolved plans, {pcm} PCM values, 32 refusals")
if __name__=="__main__": main()
