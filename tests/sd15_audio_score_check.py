"""Score compile regression: absolute ticks, pitch, velocities and material voices."""
import argparse,copy,json,pathlib,random,subprocess,tempfile
from sd15_audio_score import compile_score,pitch
from sd15_audio_tempo import sample
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_score_plan.nex"
def refuse(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid score admitted")
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); a=ap.parse_args()
    modal=[15000,-64,100,3000,4,64,800]
    wire=[650000,600,7850,200000,10000,200000,15000,96,3000,4,64]
    score=[480,500000,440000,[modal,wire],[[0,22,69,100,0],[23,45,57,96,1]]]
    cases=[score,score+[[[0,500000]]],score+[[[0,500000],[12,400000],[35,600000]]]]
    assert compile_score(cases[0],3,60)==compile_score(cases[1],3,60)
    assert pitch(69,440000)==440000 and pitch(57,440000)==220000
    assert compile_score(cases[2],3,60)[1][:2]==[1040,1080]
    rng=random.Random(819)
    for _ in range(20):
        tempo=rng.randrange(300000,600000)
        notes=[[i*3,i*3+2,rng.randrange(48,90),rng.randrange(1,128),0] for i in range(5)]
        cases.append([480,tempo,442000,[modal],notes,[[0,tempo],[7,400000]]])
    # A7 = 3520 Hz: the resolved millihertz field must remain a JSON integer.
    high=[480,500000,440000,[modal],[[0,20,105,100,0]]]
    assert compile_score(high,3,60)[0][2]==3520000
    cases.append(high)
    invalid=[]
    for i,value in ((0,23),(1,99999),(2,399999),(3,[]),(4,[[0,0,69,90,0]]),
                    (4,[[0,2,69,0,0]]),(4,[[0,2,69,90,2]]),(4,[[0,10000,69,90,0]])):
        bad=copy.deepcopy(score); bad[i]=value; invalid.append(bad)
    invalid.extend([score+[[[1,500000]]],score+[[[0,400000]]],score+[[[0,500000],[0,400000]]]])
    for j in invalid: refuse(lambda:compile_score(j,3,60))
    print("PASS score oracle: 24 plans, 11 refusals",flush=True)
    if not a.nex: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        for backend in ("run","interpret"):
            for j in cases:
                (d/"score-plan.json").write_text(json.dumps(dict(frames=3,audio_fps=60,audio_score=j)))
                p=subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=60)
                assert p.returncode==0,(backend,p.stderr)
                got=json.loads(p.stdout); expected=compile_score(j,3,60)
                assert got["audio_resolved_events"]==expected
                assert all(type(v) is int for e in got["audio_resolved_events"] for v in e)
                assert got["audio_samples_per_channel"]==2400
            for j in invalid:
                (d/"score-plan.json").write_text(json.dumps(dict(frames=3,audio_fps=60,audio_score=j)))
                p=subprocess.run([str(exe),backend,str(TOOL)],cwd=d,capture_output=True,text=True,timeout=60)
                assert p.returncode!=0 and not p.stdout
    print("PASS score runtime: 48 exact event plans, 22 refusals")
if __name__=="__main__": main()
