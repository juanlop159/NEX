"""Additional views, fixed before comparing against the unclustered scan."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
from film_test_io import ROOT, read

if len(sys.argv) != 5 or not __debug__:
    raise SystemExit("python3 tests/david_angles.py EXE FULL.nxm UNIFORM.nxm NEW_DIR")
exe, full, uniform, folder = [Path(s).resolve() for s in sys.argv[1:]]
folder.mkdir()
views = [-60, -36, 0, 28, 145]
for name, source, sha in [
    ("portrait", ROOT / "assets/david.nxm", "0d64a04ea342376bc0fabe5a7c236799c2428d0297dffb19e6839d38ce8a5178"),
    ("full", full, "de4060d0379d1114497a5b14539b694c00d17dabdc6ad59fab5f5d80f054406a"),
    ("uniform", uniform, "c586441bf621abbb3b5eb5d0b4e3033cd5a4a7644dcfc8fb38f08d54d64028b0"),
]:
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha
    path = folder / name
    path.mkdir()
    shutil.copyfile(source, path / "david.nxm")
    src = ['fn main(){ let m=read("david.nxm"); let p=array(8);',
           'p[1]=6; p[2]=0.60; p[4]=0.30; p[5]=0-55; p[6]=24;']
    for i, yaw in enumerate(views):
        src.append(f'p[0]=0+({yaw});' if yaw >= 0 else f'p[0]=0{yaw};')
        for mode in (1,2):
            src.append(f'p[7]={mode}; png("{i}-{mode}.png",480,600,img_sculpt(m,480,600,p));')
    (path / "probe.nex").write_text("\n".join(src+["}"]))
    subprocess.run([exe, "run", "probe.nex"], cwd=path, check=True, timeout=120)

errors = {}
for i, yaw in enumerate(views):
    images = {}
    for name in ("portrait", "uniform", "full"):
        images[name] = [read(folder / name / f"{i}-{mode}.png",480,600) for mode in (1,2)]
    ref, depth = images["full"]
    errors[yaw] = {}
    for name in ("portrait", "uniform"):
        rgb, mask = images[name]
        total = sum(abs(a-b) for a,b,m,d in zip(rgb,ref,mask,depth) if m or d)
        count = sum(bool(m or d) for m,d in zip(mask,depth))
        errors[yaw][name] = round(total/count,4)
report = json.dumps(errors, indent=2)
(folder / "angles.json").write_text(report+"\n")
print(report)
