"""Measure projected anatomy proxies in both procedural studies."""
from collections import Counter
import json
from pathlib import Path
import sys
from film_test_io import read

if not __debug__ or len(sys.argv)!=2:
    raise SystemExit("python3 tests/atelier_pose_check.py KIT_AFTER_ATELIER_CHECK")
kit = Path(sys.argv[1])
seen = {}
for folder in kit.glob("shot.*"):
    if not (folder/"parts.png").is_file():
        continue
    plan = json.loads((folder/"plan.json").read_text())
    name = plan["scene"]
    if name not in ("mona_lisa", "last_supper"):
        continue
    w,h = plan["width"],plan["height"]
    parts = json.loads((folder/"geometry.json").read_text())
    image = read(folder/"frame_000.png", w, h)
    ids = read(folder/"parts.png",w,h)
    keys = [r*256+g-1 for r,g in zip(ids[::3],ids[1::3])]
    heads = [i for i,v in enumerate(parts) if v[0]==4]
    visible = Counter(keys)
    assert all(visible[i]>=10 for i in heads)
    if name=="last_supper":
        # Sleeves and robes must not pierce the front of the table.
        assert all(index < 0 or parts[index][0] != 5 for index in keys[int(.74*h)*w:])
        # Check spacing of visible heads against the separate manual guide.
        guide = [(155,293),(198,299),(233,298),(313,327),(336,307),(368,308),
                 (510,298),(595,296),(619,299),(650,282),(795,296),(861,296),(908,302)]
        assert len(heads)==len(guide)
        for i,(x,y) in zip(heads,guide):
            indices = [k for k,key in enumerate(keys) if key==i]
            sx = sum(k%w+.5 for k in indices)/len(indices)/w*1000
            sy = sum(k//w+.5 for k in indices)/len(indices)/h*561
            assert abs(sx-x)<18 and abs(sy-y)<18, (i,sx,sy)
    else:
        # No isolated visible skin islands in the crossed hands.
        hand = {k for k,i in enumerate(keys) if i>=0 and parts[i][0]==8 and
                int(parts[i][9])>>16 > 160 and k//w>h*.67}
        assert len(hand)>100
        todo = [hand.pop()]
        while todo:
            i = todo.pop()
            for step in (-1,1,w,-w,w-1,w+1,-w-1,-w+1):
                if i+step in hand:
                    hand.remove(i+step)
                    todo.append(i+step)
        assert not hand, len(hand)
    seen.setdefault(name,{})[plan["key_deg"]] = image
for name in ["mona_lisa","last_supper"]:
    a,b = seen[name][-42], seen[name][42]
    print(name, "mean absolute relighting delta", round(sum(abs(x-y) for x,y in zip(a,b))/len(a),4))
