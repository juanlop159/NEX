"""Same-executable, alternating-order soundtrack source A/B.

This driver measures complete hosted NEX process wall time, including
compilation, planning, synthesis and WAV writing, not an isolated kernel.
No absolute speedup claim beyond the supplied job, binary and sources.
"""
import argparse
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import tempfile
import time
from sd15_sequence_audio import plan,verify_manifest,verify_pcm

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def snapshot(root):
    # Record the entire provided NEX library surface and exact entrypoint.
    # A minimal isolated source fixture is permitted; no full-tree claim.
    files=sorted((root/"lib").rglob("*.nex"))+[root/"tools/creator_audio_plan.nex"]
    assert len(files)>1
    return {str(p.relative_to(root)):digest(p) for p in files}

def summarize(records,pairs):
    assert type(pairs) is int and 1<=pairs<=10 and len(records)==2*pairs
    sides={"reference":[],"candidate":[]}; wavs=set()
    for i,r in enumerate(records):
        pair=i//2; expected=("reference","candidate") if pair%2==0 else ("candidate","reference")
        assert type(r["pair"]) is int and r["pair"]==pair and r["side"]==expected[i%2]
        assert type(r["seconds"]) in (float,int) and 0<r["seconds"]<3600
        assert isinstance(r["wav_sha256"],str) and re.fullmatch(r"[0-9a-f]{64}",r["wav_sha256"])
        wavs.add(r["wav_sha256"])
        sides[r["side"]].append(r["seconds"])
    assert len(wavs)==1,"WAV drift between sources or repeats"
    ref=statistics.median(sides["reference"]); cand=statistics.median(sides["candidate"])
    return dict(reference_median_seconds=ref,candidate_median_seconds=cand,
                reference_over_candidate=ref/cand,wav_sha256=next(iter(wavs)),pairs=pairs)

def main():
    if not __debug__: raise SystemExit("assertions required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nex",type=pathlib.Path,required=True)
    ap.add_argument("--reference",type=pathlib.Path,required=True)
    ap.add_argument("--candidate",type=pathlib.Path,required=True)
    ap.add_argument("--job",type=pathlib.Path,required=True)
    ap.add_argument("--out",type=pathlib.Path,required=True)
    ap.add_argument("--pairs",type=int,default=5)
    a=ap.parse_args()
    assert 1<=a.pairs<=10
    exe=a.nex.resolve(strict=True); roots={s:getattr(a,s).resolve(strict=True) for s in ("reference","candidate")}
    assert roots["reference"]!=roots["candidate"]
    job=json.loads(a.job.read_text()); assert plan(job)
    sources={side:snapshot(root) for side,root in roots.items()}
    binary=digest(exe); records=[]; manifests=[]
    a.out.mkdir(parents=True,exist_ok=False)
    for pair in range(a.pairs):
        order=("reference","candidate") if pair%2==0 else ("candidate","reference")
        for side in order:
            d=a.out/f"{pair:02d}-{side}"; d.mkdir()
            (d/"audio-plan.json").write_text(json.dumps(job,sort_keys=True,separators=(",",":")))
            cmd=[str(exe),"run",str(roots[side]/"tools/creator_audio_plan.nex"),"0"]
            start=time.monotonic()
            p=subprocess.run(cmd,cwd=d,capture_output=True,text=True,timeout=600)
            elapsed=time.monotonic()-start
            (d/"stdout.txt").write_text(p.stdout); (d/"stderr.txt").write_text(p.stderr)
            assert p.returncode==0,(pair,side,p.stderr)
            manifest=json.loads(p.stdout); verify_manifest(job,manifest); manifests.append(manifest)
            wav=d/"resonance.wav"; verify_pcm(wav,job,job["audio_fps"])
            records.append(dict(pair=pair,side=side,seconds=elapsed,wav_sha256=digest(wav)))
    assert all(m==manifests[0] for m in manifests)
    assert digest(exe)==binary and all(snapshot(roots[s])==v for s,v in sources.items())
    result=dict(schema="nex-audio-source-ab/1",scope="direct hosted process wall time",
                binary_sha256=binary,source_blobs=sources,job=job,records=records,**summarize(records,a.pairs))
    (a.out/"report.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result,sort_keys=True))
if __name__=="__main__": main()
