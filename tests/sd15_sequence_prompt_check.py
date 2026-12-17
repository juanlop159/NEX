"""No-weight transition prompt boundary tests, optional exact original tokenizer gate."""
import argparse
import json
import pathlib
import subprocess
import tempfile
from sd15_prompt_input import pinned_bytes,parse_ids
from sd15_sequence_prompt import resolve_job

ROOT=pathlib.Path(__file__).resolve().parents[1]
TOOL=ROOT/"tools/creator_sd15_transition.nex"

def refused(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid prompt job accepted")

def main():
    if not __debug__: raise SystemExit("assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nex",type=pathlib.Path)
    p.add_argument("--vocab",type=pathlib.Path)
    p.add_argument("--merges",type=pathlib.Path)
    p.add_argument("--timeout",type=int,default=600)
    a=p.parse_args()
    assert (a.vocab is None)==(a.merges is None)
    assert a.vocab is None or a.nex is not None
    base=dict(seed=17,end_seed=73,frames=3,steps=2,guidance=1,latent_side=8)
    explicit=dict(base,positive_ids=[49406,3306,49407],negative_ids=[49406,49407])
    natural=dict(base,prompt_files=1)
    assert resolve_job(explicit,None,None,None,None,None,a.timeout)==(explicit,None)
    for j in (dict(explicit,prompt_files=True),dict(explicit,prompt_files=2),base,natural,dict(explicit,prompt_files=1)):
        refused(lambda:resolve_job(j,None,None,None,None,None,a.timeout))
    refused(lambda:resolve_job(explicit,None,"prompt",None,None,None,a.timeout))
    if a.nex is None:
        print("PASS sequence prompt boundary: legacy identity, six refusals; NEX execution not selected")
        return
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp)
        def run(mode,frame,job,backend="run"):
            (d/"sd15-transition.json").write_text(json.dumps(job))
            return subprocess.run([str(exe),backend,str(TOOL),str(mode),str(frame)],cwd=d,
                                  capture_output=True,text=True,timeout=a.timeout)
        for backend in ("run","interpret"):
            r=run(7,0,explicit,backend)
            assert r.returncode==0,r.stderr
            assert list(map(int,r.stdout.splitlines()))==explicit["positive_ids"]+explicit["negative_ids"]
            for j in (dict(explicit,prompt_files=1),dict(explicit,prompt_files=2),base,natural):
                r=run(-1,0,j,backend)
                assert r.returncode!=0 and not r.stdout
        if a.vocab is not None:
            # Pinned source bytes copied once, independently checked against
            # the existing single-image NEX tokenizer entrypoint.
            (d/"clip-vocab.json").write_bytes(pinned_bytes(a.vocab,"vocab.json",2097152))
            (d/"clip-merges.txt").write_bytes(pinned_bytes(a.merges,"merges.txt",1048576))
            prompt=d/"prompt.txt"; negative=d/"negative.txt"
            prompt.write_text("A red fox in a snowy forest.",encoding="ascii")
            negative.write_text("blurry, low quality",encoding="ascii")
            resolved,proof=resolve_job(natural,exe,prompt,negative,a.vocab,a.merges,a.timeout)
            assert proof["original_job"]==natural
            assert len(resolved["positive_ids"])==len(resolved["negative_ids"])==77
            for backend in ("run","interpret"):
                r=run(7,0,natural,backend)
                assert r.returncode==0,r.stderr
                assert parse_ids(r.stdout)==(resolved["positive_ids"],resolved["negative_ids"])
                for mode,frame in ((-1,0),(-2,12)):
                    r=run(mode,frame,natural,backend)
                    q=run(mode,frame,resolved,backend)
                    assert r.returncode==q.returncode==0,(r.stderr,q.stderr)
                    manifest=json.loads(r.stdout); assert manifest.pop("prompt_files")==1
                    assert manifest==json.loads(q.stdout)
            assert not list(d.glob("*.png")) and not list(d.glob("*.wav"))
            print("PASS pinned transition prompt: exact 154 IDs on both hosted paths and four matched manifests")
    print("PASS sequence prompt boundary: legacy identity, six host refusals and eight NEX refusals")
if __name__=="__main__": main()
