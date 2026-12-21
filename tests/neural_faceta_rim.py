"""No models. Exercise a translated and reflected contour and optional Vigía takes."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/neural'))
from faceta_rim import Rim


def cases(nex, tmp):
    y, x = np.indices((512,512))
    total = 0
    for side, cx, cy, d in ((-1,291,216,64), (1,216,193,96)):
        u = side*(x-cx)
        mask = np.abs(u) <= 1.5*d
        Image.fromarray(mask.astype('uint8')*255).save(tmp/'component.png')
        # Two-tone skin, a coherent distant wall and a narrow neutral fringe.
        base = np.full((512,512,3),165,'uint8')
        base[u<=1.42*d] = [184,125,107]
        base[(u<=1.42*d) & (y<cy)] = [157,114,103]
        fringe = (u>1.42*d) & (u<1.61*d) & (abs(y-cy)<.37*d)
        faulty = base.copy()
        faulty[fringe] = 62
        hair = faulty.copy()
        hair[u<=1.42*d] = [34,28,25]
        texture = faulty.copy()
        texture[(u>1.61*d) & (x%2==0)] = 10
        for frame in (base, hair, texture, faulty):
            rim = Rim(nex,tmp,[cx,cy,d],tmp,frame)
            out = rim.apply(frame,0.)
            if frame is faulty:
                assert np.array_equal(out[~fringe],base[~fringe])
                assert (out[fringe]==165).mean()>.65
                moved = faulty.copy()
                moved[fringe] = [198,130,109]
                assert np.array_equal(rim.apply(moved,9.),moved)
                assert np.array_equal(rim.apply(frame,0.),out)
            else:
                assert np.array_equal(out,frame)
                assert not any(s['active'] for s in rim.report.values())
            total += 1
    return total


def takes(nex,tmp,root):
    result = {}
    for bank, folder in (('eli','final'),('luz','luzfinal')):
        path = root/folder
        take = json.loads((path/'take.json').read_text())
        assert len(take['records'])==80
        size, water, motion = [], [], []
        for i, rec in enumerate(take['records']):
            with Image.open(path/f'frame_{i:03}.png') as im:
                frame = np.array(im)
            if i==0:
                rim = Rim(nex,tmp,take['eye'],root/bank,frame)
            out = rim.apply(frame,rec['projection']['yaw'])
            if i==0:
                opening = out
            changed = np.any(out!=frame,axis=-1)
            size.append(int(changed.sum()))
            if bank=='eli':
                red,green,blue = frame.astype(int).transpose(2,0,1)
                skin = (red>90)&(red-green>20)&(red-blue>25)
                assert not changed[skin].any()
                assert not changed[:,:397].any()
                assert not changed[:,425:].any()
                zone = np.s_[175:221,403:419]
                bg = frame[175:221,426:442].mean(axis=1,keepdims=True)
                error = [float(np.abs(a[zone]-bg).mean()) for a in (frame,out)]
                assert error[1]<error[0]
                water.append(error)
                # Compare consecutive control and corrected frames over the
                # same native pixels, without interpolating or registration.
                current = np.stack([frame[zone],out[zone]]).astype(float)
                if i:
                    motion.append(np.abs(current-previous).mean(axis=(1,2,3)))
                previous = current
            else:
                assert not changed.any()
        assert np.array_equal(opening,out)
        result[bank] = dict(report=rim.report, frames=len(size),
                            changed_range=[min(size),max(size)])
        if water:
            result[bank]['peak_frame_to_frame_mae'] = np.max(motion,axis=0).tolist()
            result[bank]['mean_abs_rgb_to_adjacent_rows'] = np.mean(water,axis=0).tolist()
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nex',type=Path,required=True)
    parser.add_argument('--controls',type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='rim-') as directory:
        tmp = Path(directory)
        report = {'synthetic': cases(args.nex,tmp)}
        if args.controls:
            report.update(takes(args.nex,tmp,args.controls))
        print(json.dumps(report,sort_keys=True))
