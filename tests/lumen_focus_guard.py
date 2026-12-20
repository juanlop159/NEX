"""Check actual priority and falloff on overlaps absent from the three measured films."""
import json
from pathlib import Path
import tempfile

import numpy as np
from lumen_eyes import Image,digest
from focus_layer import merge
from premiere import read_rgb


def check(tmp):
    def write(name,arr):
        path=tmp/(name+'.png')
        Image.fromarray(arr).save(path)
        return path
    base=np.full((396,704,3),110,np.uint8)
    src=write('source',base)
    edit=base.copy()
    edit[40,60,2]=199
    current=write('current',edit)
    frame={'tick':31,'sha256':digest(current)}
    trial=base.copy()
    trial[40,60:69]=[20,200,110]
    proposed=write('proposal',trial)
    out=tmp/'composed.png'
    record={'sha256':digest(proposed)}
    result=merge(current,src,proposed,out,frame,record)
    assert result==dict(frame,sha256=digest(out)) and record['overlap']==1 and record['changed']==8
    expected=trial.copy()
    expected[40,60]=edit[40,60]
    # cubic falloff at 1/3 and 2/3, with both signs on the same pixel
    expected[40,61]=[87,133,110]
    expected[40,62]=[43,177,110]
    assert np.array_equal(read_rgb(out),expected)
    for path,count in [(src,0),(current,1)]:
        rec={'sha256':digest(path)}
        dest=tmp/('same-'+path.name)
        assert merge(current,src,path,dest,frame,rec)==frame
        assert dest.read_bytes()==current.read_bytes() and rec['overlap']==count and rec['changed']==0
    try:
        merge(current,src,src,tmp/'bad.png',frame,record)
    except ValueError as exc:
        assert 'input changed' in str(exc)
    else:
        raise AssertionError('accepted wrong proposal')
    assert not (tmp/'bad.png').exists()
    return dict(protected=1,changed=8,no_changes=2,corrupt_rejected=1)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(check(Path(tmp))))
