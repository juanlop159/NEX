"""Independent fixed-window test of the Eli harbor study, using the jury's regions."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

WINDOWS = dict(nose=(290,217,20,20), mouth=(263,250,64,27),
               beard=(253,305,60,29), hair=(232,21,82,34),
               ear_left=(190,164,13,53), ear_right=(388,150,18,69),
               eye_left=(223,163,54,30), eye_right=(307,151,56,33),
               background=(0,44,76,55))


def read(path):
    with Image.open(path) as photo:
        assert photo.size == (512,512) and photo.mode == 'RGB'
        x = np.asarray(photo)
    y = np.rint(x @ [.2126, .7152, .0722]).astype('f')
    return x, y


def displacement(origin, current, box):
    x, y, w, h = box
    left, right = max(0, x-24), min(512, x+w+24)
    score = cv2.matchTemplate(current[y:y+h, left:right], origin[y:y+h, x:x+w],
                              cv2.TM_CCOEFF_NORMED)
    delta = int(score.argmax())+left-x
    patch = current[y:y+h, x+delta:x+delta+w]
    sharp = .5*sum(np.abs(np.diff(patch, axis=k)).mean() for k in (0,1))
    return [delta, round(float(score.max()), 4), round(float(sharp), 3)]


def measure(folder):
    clip = json.loads((folder/'turn.json').read_bytes())
    job = json.loads((folder/'orilla.json').read_bytes())
    assert job['specs'][0]['seed'] == 2654 and job['specs'][1]['seed'] == 8143
    assert job['eye'] == [279.75,173.75,77.5]
    assert clip['head']['start'] == [*job['eye'],0]
    frames = [read(folder/f'pose_{i:02}.png') for i in range(24)]
    rgb, origin = frames[0]
    area = np.s_[108:145,430:511]
    motion = {key:[displacement(origin, frame, box) for _,frame in frames]
              for key, box in WINDOWS.items()}
    return dict(yaw=clip['head']['finish'][3], rgb=rgb[area].mean((0,1)).round(2).tolist(),
                median_y=float(np.median(origin[area])), motion=motion)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    a,b = [json.loads((path/'orilla.json').read_bytes()) for path in (args.control,args.candidate)]
    for key in ('specs','prefix','noise','eye','side','actor'):
        assert a[key] == b[key], key
    def fingerprint(job):
        return [s['state'] for s in job['results']['scene']['trace']]
    assert len(fingerprint(a)) == 20 and fingerprint(a) == fingerprint(b)
    print(json.dumps(dict(columns=['dx_px','zncc','neighbor_difference'], windows=WINDOWS,
                          control=measure(args.control), candidate=measure(args.candidate))))
