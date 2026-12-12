"""Compact composed score, plate, room and exact PCM regression."""
import argparse,copy,json,pathlib,struct,subprocess,tempfile
from sd15_sequence_audio import plan,reference,verify_pcm,verify_manifest,events_for,body_modes_for
from sd15_media import check_avi
ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_audio_plan.nex"
FIXTURE=ROOT/"tests/sd_sequence_audio_fixture.nex"
def fixture():
    return dict(frames=3,audio_fps=60,
        audio_score=[480,500000,440000,
                     [[15000,-64,100,3000,4,64,800],
                      [650000,600,7850,200000,10000,200000,15000,96,3000,4,64]],
                     [[0,22,69,100,0],[23,45,57,96,1]],[[0,500000],[12,400000],[35,600000]]],
        audio_plate_design=[650000,420000,9000,450,10000,9000,2,3,75,95,155,190,200,14000,1],
        audio_room_taps=[[40,8192,1]])
def refuse(fn):
    try: fn()
    except (AssertionError,KeyError): return
    raise AssertionError("invalid composed audio accepted")
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("nex",nargs="?",type=pathlib.Path); a=ap.parse_args()
    j=fixture(); explicit=dict(j)
    explicit["audio_events"]=events_for(j); del explicit["audio_score"]
    explicit["audio_body_modes"]=body_modes_for(j); del explicit["audio_plate_design"]
    assert reference(j)==reference(explicit)
    p=plan(j); verify_manifest(j,p)
    for field,v in (("audio_body_modes",True),("audio_body_sample_pairs",0),
                    ("audio_body_source","wrong"),("audio_source","physical-string/1")):
        refuse(lambda:verify_manifest(j,dict(p,**{field:v})))
    for bad in (dict(j,audio_events=[]),dict(j,audio_body_modes=[]),
                dict(j,audio_score=[]),dict(explicit,audio_body_modes=None)):
        refuse(lambda:plan(bad))
    altered=copy.deepcopy(p); altered["audio_body_resolved_modes"][0][2]+=1
    refuse(lambda:verify_manifest(j,altered))
    print("PASS composed audio: source equivalence and 9 refusals",flush=True)
    if not a.nex: return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp); baseline=None; count=0
        for backend,job in (("run",j),("interpret",j),("run",explicit)):
            (d/"audio-plan.json").write_text(json.dumps(job))
            r=subprocess.run([str(exe),backend,str(TOOL),"0"],cwd=d,capture_output=True,text=True,timeout=300)
            assert r.returncode==0,r.stderr
            verify_manifest(job,json.loads(r.stdout))
            pcm=verify_pcm(d/"resonance.wav",job,60)
            if baseline is None: baseline=pcm
            else: assert pcm==baseline
            count+=len(pcm)//2
        r=subprocess.run([str(exe),"run",str(FIXTURE),"8"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        r=subprocess.run([str(exe),"movie",".","60","3","sequence.avi"],cwd=d,capture_output=True,text=True,timeout=300)
        assert r.returncode==0,r.stderr
        check_avi(d/"sequence.avi",3,60,baseline)
    print(f"PASS NEX composition: {count} PCM values, exact source and backend equality, 9600 muxed bytes")
if __name__=="__main__": main()
