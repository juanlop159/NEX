"""Same camera and shader on the portable mesh and unclustered KAS2232."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
from film_test_io import ROOT, read

if not __debug__ or len(sys.argv) not in (4,5):
    raise SystemExit("python3 tests/david_benchmark.py EXE FULL.nxm NEW_DIR [UNIFORM.nxm]")
exe, full, folder = map(lambda p: Path(p).resolve(), sys.argv[1:4])
folder.mkdir()
w, h = 960, 1200
prompt = "Imagen del David, retrato, luz desde la derecha"
result = {"prompt": prompt, "width": w, "height": h}
images, masks = [], []
candidate = ("kit", ROOT / "assets/david.nxm", "0d64a04ea342376bc0fabe5a7c236799c2428d0297dffb19e6839d38ce8a5178")
if len(sys.argv) == 5:
    candidate = ("uniform", Path(sys.argv[4]), "c586441bf621abbb3b5eb5d0b4e3033cd5a4a7644dcfc8fb38f08d54d64028b0")
for name, source, sha in [
    candidate,
    ("full", full, "de4060d0379d1114497a5b14539b694c00d17dabdc6ad59fab5f5d80f054406a"),
]:
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha
    path = folder / name
    path.mkdir()
    shutil.copyfile(source, path / "david.nxm")
    (path / "prompt.txt").write_text(prompt)
    subprocess.run([exe, "run", ROOT / "examples/creator/david.nex", str(w), "0"],
                   cwd=path, check=True, timeout=120)
    image = read(path / "frame_000.png", w, h)
    images.append(image)
    masks.append(read(path / "depth.png", w, h)[::3])
    result[name] = dict(mesh_sha256=sha, rgb_sha256=hashlib.sha256(image).hexdigest())

intersection = sum(bool(a and b) for a,b in zip(*masks))
union = sum(bool(a or b) for a,b in zip(*masks))
result["silhouette_iou"] = round(intersection/union, 6)
result["rgb_mae_8bit"] = {}
for name, rect in dict(subject=(0,0,w,h), curls=(210,215,660,430),
                       eyes=(190,535,565,665), lips=(273,789,480,905)).items():
    x0,y0,x1,y1 = rect
    count = total = 0
    for y in range(y0,y1):
        for x in range(x0,x1):
            i = y*w+x
            if masks[0][i] or masks[1][i]:
                count += 3
                total += sum(abs(images[0][j]-images[1][j]) for j in range(i*3,i*3+3))
    result["rgb_mae_8bit"][name] = round(total / count, 4)
report = json.dumps(result, indent=2, ensure_ascii=False)
(folder / "metrics.json").write_text(report+"\n")
print(report)
