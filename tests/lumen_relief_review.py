"""Replay paired eye and surface diagnostics without models, films or Vision."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from lumen_eyes_review import HERE,review


TAKES=('ciro','ines','luz','nai','ubuntu','vera')
MEDIA=('png','mp4')


def surface(doc,eyes):
    assert doc['videos']==eyes['video'] and doc['actor']==eyes['actor']
    assert doc['medium']==eyes['medium'] and doc['anchor']==210
    assert doc['views']==[0,49,51,54,56,59,80]
    for key,start,n in [('rows',146,6),('steps',147,2)]:
        x=np.asarray(doc[key],dtype=float)
        order=[[t,c] for t in range(start,192) for c in (0,1)]
        assert x.shape==(len(order),n+3) and np.isfinite(x).all()
        assert np.array_equal(x[:,:2],order)
        assert np.all((x[:,2]>=1209*(.8 if key=='rows' else .6))&(x[:,2]<=1209))
        assert np.all(x[:,2]==np.floor(x[:,2]))
        if key=='rows':
            assert np.max(abs(x[:,3:5]))<=1+1.e-12 and np.all(x[:,5:]>=0)
        else:
            assert np.all(x[:,3:]>=0)
        # Recompute the same column means as the measurement script.
        assert np.array_equal(x[:,3:].mean(0),doc['mean' if key=='rows' else 'motion'])
    r,s,_,_,a,b=doc['mean']
    return dict(correlation=dict(before=r,after=s),error=dict(before=a,after=b))


def regressions(exe,rows):
    expected=[i for i,(a,b,sign) in enumerate(rows) if (b<a if sign==1 else b>a)]
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/'pairs.json').write_text(json.dumps(rows,separators=(',',':'),allow_nan=False))
        for mode in ('interpret','run'):
            cmd=[exe.resolve(),mode,HERE/'alerts.nex']
            data=subprocess.check_output(cmd,cwd=tmp,env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
            assert list(map(int,data.split()))==expected
    return expected


def assess(exe,folder,takes):
    docs=[]
    material={}
    for take in takes:
        for medium in MEDIA:
            key=take+'-'+medium+'.json'
            eyes=json.loads((folder/'eyes'/key).read_bytes())
            assert eyes['take']==take and eyes['medium']==medium
            assert [s[0] for s in eyes['summary']]==[68,68,64,64]
            docs.append(eyes)
            material[take,medium]=surface(json.loads((folder/'surface'/key).read_bytes()),eyes)
    detail=review(exe,docs)
    rows,labels=[],[]
    for take in takes:
        for medium in MEDIA:
            values=detail[take][medium]
            values.update(material[take,medium])
            for name,p in values.items():
                rows.append([p['before'],p['after'],1 if name=='correlation' else -1])
                labels.append((take+'.'+medium,name))
    failures={}
    for i in regressions(exe,rows):
        label,name=labels[i]
        a,b,_=rows[i]
        failures.setdefault(label,{})[name]=float(format(b-a,'.4g'))
    return detail,dict(checked=len(rows),worse=failures)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('--take',choices=TAKES)
    p.add_argument('--records',type=Path,default=HERE/'measurements/relief')
    p.add_argument('--details',action='store_true')
    p.add_argument('--gate',action='store_true',help='exit 3 on any regression')
    args=p.parse_args()
    detail,alerts=assess(args.nex,args.records,[args.take] if args.take else TAKES)
    print(json.dumps(detail if args.details else alerts,separators=(',',':'),allow_nan=False))
    if args.gate and alerts['worse']:
        raise SystemExit(3)
