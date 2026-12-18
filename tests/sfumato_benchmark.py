"""Independent decoder. Evaluate withheld RGB samples and local features."""
import hashlib
import json
from pathlib import Path
import sys
from film_test_io import read

if not __debug__ or len(sys.argv) != 3:
    raise SystemExit("python3 tests/sfumato_benchmark.py lisa|supper STUDY_DIR")
name, path = sys.argv[1], Path(sys.argv[2])
w, h, digest, boxes = {
    "lisa": (960, 1431, "5f223c31ba0a477eb7cbe5e5f959d822cbfc46081b19b96498cbd5601d9ac81d",
             {"eyes": (333,283,562,380), "mouth": (372,406,508,490),
              "hands": (190,1040,579,1355), "cloth": (316,801,717,1025)}),
    "supper": (1920,1077,"875a6c9c6ecc96a65b26d6de47d96136fab36eeadcfcacb71a79edf8eef68d77",
               {"heads": (210,483,1800,675), "center": (858,514,1100,730),
                "table": (211,766,1790,863)}),
}[name]
assert hashlib.sha256((path/"reference.jpg").read_bytes()).hexdigest()==digest
target = read(path/"target.png", w, h)
counts = json.loads((path/"marks.json").read_text())
assert len(counts) == 7 and counts == sorted(counts)
assert (path/"study.nxg").stat().st_size == 8+12*counts[-1]


def measure(box):
    x0,y0,x1,y1 = box
    # Independently enumerate the one hidden sample per four pixels.
    indices = []
    for j in range(y0//2, (y1+1)//2):
        for i in range(x0//2, (x1+1)//2):
            m = (i*2654435769 ^ j*2246822507) & 0xffffffff
            code = (m ^ (m>>16)) % 4
            x, y = 2*i+code%2, 2*j+code//2
            if x0<=x<x1 and y0<=y<y1:
                indices.append(3*(y*w+x))
    def score(image):
        total = 0
        for k in indices:
            total += abs(image[k]-target[k])+abs(image[k+1]-target[k+1])+abs(image[k+2]-target[k+2])
        return round(total/(3*len(indices)),4)
    return {"pixels": len(indices), "mae_rgb8": [score(img) for img in images]}


images = [read(path/f"pass-{i}.png", w, h) for i in (3,5,7)]
result = {"name":name, "jpeg_sha256":digest, "passes":[3,5,7], "marks":counts, "full":measure((0,0,w,h))}
for key, box in boxes.items():
    result[key] = measure(box)
print(json.dumps(result,indent=2))
for key in ["full", *boxes]:
    coarse, middle, fine = result[key]["mae_rgb8"]
    assert fine < middle < coarse, (name,key,result[key])
