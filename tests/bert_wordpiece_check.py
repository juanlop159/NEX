#!/usr/bin/env python3
"""Pinned BERT vocabulary gate and ASCII text-to-hidden-state parity."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import tempfile
import urllib.request
from bert_tiny_check import REV,SHA,digest
from wordpiece_check import check,reference
from taesd_check import ROOT,measured

VOCAB_SHA="07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--weights",type=pathlib.Path,required=True)
    p.add_argument("--nex",type=pathlib.Path,required=True)
    p.add_argument("--report",type=pathlib.Path,required=True)
    a=p.parse_args()
    assert digest(a.weights)==SHA and not a.report.exists()
    url=f"https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/resolve/{REV}/vocab.txt"
    with urllib.request.urlopen(url,timeout=90) as r:
        raw=r.read(1048577)
    assert len(raw)<=1048576 and hashlib.sha256(raw).hexdigest()==VOCAB_SHA,"vocabulary hash mismatch"
    words=raw.decode("utf-8").splitlines()
    assert len(words)==30522 and len(set(words))==30522
    assert reference(b"Hello world",words)==[101,7592,2088,102]
    exe=a.nex.resolve()
    check([("run",[str(exe),"run"]),("interpret",[str(exe),"interpret"])],words)
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=pathlib.Path(tmp)
        (work/"vocab.txt").write_bytes(raw)
        (work/"bert-tiny.safetensors").write_bytes(a.weights.read_bytes())
        src=ROOT/"tests"/"image_external"/"bert_wordpiece.nex"
        for mode in ("run","interpret"):
            out,stats=measured([str(exe),mode,str(src)],work,900)
            assert out.strip()=="PASS BERT ASCII text-to-hidden-state parity",out
            results.append(dict(stats,mode=mode))
    report={"schema":"nex-bert-wordpiece/1","source_commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),"checkpoint_sha256":SHA,"vocabulary_revision":REV,"vocabulary_sha256":hashlib.sha256(raw).hexdigest(),"vocabulary_entries":len(words),"runs":results,"scope":"ASCII subset, pinned vocabulary and exact parity with explicit token IDs; not Unicode-complete"}
    with a.report.open("x",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
