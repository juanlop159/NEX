"""Head-space oracle and same-input cross-machine replay. No weights or model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'tools/lumen'
sys.path.insert(0,str(HERE))
from chart import Chart, control, digest, m
from continuity import sockets, Surface
from finish import sources


def projection(rows):
    # Independent matrix construction from the stage and lamp coordinates.
    result=[]
    for row in rows:
        a,b,c=np.deg2rad(row[[1,34,35]])
        yaw=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        pitch=np.array([[1,0,0],[0,np.cos(b),np.sin(b)],[0,-np.sin(b),np.cos(b)]])
        roll=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
        lamp=np.array([*row[16:18],.87])
        half=lamp/np.linalg.norm(lamp)+[0,0,1]
        local=(roll@pitch@yaw).T@(half/np.linalg.norm(half))
        rays=row[44:50].reshape(2,3)
        pts=.38*rays+.62*local
        response=np.clip((rays@local-.58)/.28,0,1)
        result.append(np.column_stack((rays,pts[:,:2],response)))
    return np.array(result)


def geometry(nex,rows):
    rng=np.random.default_rng(2204)
    custom=rows.copy()
    for i,threshold in ((1,38),(34,14),(35,14),(16,1.5),(17,1.1)):
        custom[:,i]=rng.uniform(-threshold,threshold,len(rows))
    vec=rng.uniform(-.34,.34,(len(rows),2,3))
    vec[...,2]=1
    vec/=np.linalg.norm(vec,axis=-1,keepdims=True)
    custom[:,44:50]=vec.reshape(-1,6)
    custom[0,44:50]=[0,0,1]*2
    peak=0
    for track in (rows,custom):
        actual=sockets(nex,track)
        assert np.array_equal(actual,sockets(nex,track,'interpret'))
        peak=max(peak,float(np.max(np.abs(actual-projection(track)))))
    assert peak<1e-10,peak
    bad=custom[:1].copy()
    bad[0,46]=0
    try:
        sockets(nex,bad)
    except subprocess.CalledProcessError:
        pass
    else:
        raise AssertionError('invalid eye ray accepted')
    return peak


def main(nex,out):
    path=HERE/'study/nai'
    fixture=HERE/'fixture'
    if out:
        out.mkdir()
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        (tmp/'result.json').write_bytes((path/'control.json').read_bytes())
        base,specs,rows,_=control(nex,tmp)
        doc=m.manifest(path/'result.json')
        proof=doc['identity']['lumen']
        assert proof['source']==digest(tmp/'result.json') and proof['programs']==sources()
        result=dict(machine=platform.machine(),nex=digest(nex),control=proof['source'],
                    ticks={},rays=4*len(rows),peak=geometry(nex,rows))
        chart=Chart(nex,fixture,base['identity'],specs,0)
        try:
            assert digest(chart.path)==proof['subject']
            result.update(actor=proof['subject'],rows=base['identity']['rows'])
            view=Surface(nex,tmp,chart,rows,proof['noise'])
            for k in (0,61,158,170,194):
                frame=fixture/f'{k:03d}.png'
                sha=doc['frames'][k]['sha256']
                assert digest(frame)==sha and doc['frames'][k]['role']==0
                with Image.open(frame) as im:
                    data=np.asarray(im)
                assert data.shape==(396,704,3)
                rgb,stats=view.frame(data,rows[k],k)
                assert stats['changed']==(data!=rgb).any(axis=-1).sum()>0
                assert (rows[k,11]>=.86)==(stats['aperture']==0)
                raw=hashlib.sha256(rgb.tobytes()).hexdigest()
                if out:
                    Image.fromarray(rgb).save(out/f'{k:03d}.png')
                result['ticks'][k]=dict(input=sha,rgb24=raw,**stats)
        finally:
            chart.close()
        return result


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    print(json.dumps(main(a.nex.resolve(),a.out),indent=2,allow_nan=False))
