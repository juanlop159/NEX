"""Regression for a second horizontal edge during the jazz smile only."""
import argparse
import json
from pathlib import Path

import cv2

from acting_movie import picture


def inspect(folder):
    player=cv2.VideoCapture(str(folder/'film.mp4'))
    values=[]
    try:
        for k in range(229):
            ok,frame=player.read()
            assert ok and frame.shape==(512,512,3)
            if k<224:
                continue
            def slope(rgb):
                gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)[:,215:229].mean(axis=1)
                return float(gray[253]-gray[250])
            values.append([k,slope(cv2.imread(str(picture(folder,k)))),slope(frame)])
    finally:
        player.release()
    return values


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    if not __debug__:
        p.error('enable assertions')
    values=inspect(p.parse_args().folder)
    print(json.dumps(dict(contrast=values)))
    assert max(max(x[1:]) for x in values)<=0,'residual shadow above left lip corner'
