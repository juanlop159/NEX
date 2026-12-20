"""Negative CLI checks with real takes, no edits to the user inputs."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import tempfile

if not __debug__:
    raise SystemExit('enable assertions')

p=argparse.ArgumentParser(description=__doc__)
for arg in ('scene','cache','directed','natural','other_scene'):
    p.add_argument(arg,type=Path)
a=p.parse_args()
tool=Path(__file__).resolve().parents[1]/'parpadeo'
with tempfile.TemporaryDirectory() as tmp:
    altered=Path(tmp)/'altered'
    (altered/'final').mkdir(parents=True)
    doc=json.loads((a.directed/'final/result.json').read_bytes())
    doc['identity']['script']='0'*64
    (altered/'final/result.json').write_text(json.dumps(doc))
    trials=[(a.scene,a.natural,'expected a directed performance'),
            (a.other_scene,a.directed,'different performance'),
            (a.scene,altered,'different performance')]
    for i,(scene,performance,reason) in enumerate(trials):
        out=Path(tmp)/str(i)
        run=subprocess.run([sys.executable,tool,scene,performance,'--cache',a.cache,'-o',out],
                           capture_output=True,text=True,timeout=60)
        assert run.returncode and reason in run.stderr,(run.stdout,run.stderr)
        assert not out.exists()
print('PASS refused original gaze, unrelated scene and stale program before output')
