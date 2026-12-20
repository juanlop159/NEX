"""Compose focused material only under pixels still owned by the source."""
import io
import json
import subprocess
import sys

from chart import HERE,Image,WEIGHTS,cv2,digest,m,np,require,smooth
from continuity import ENV
from finish import validate


def replay(a,tmp,rows,source):
    work=tmp/'focus'
    raw=subprocess.check_output([sys.executable,HERE/'focus_pass.py',a.nex,a.source,
                                 a.cache,a.weights,work],env=ENV)
    report=json.loads(raw)
    expected=[i for i,row in enumerate(rows) if row[0]==1 and abs(row[1])<20]
    require(report['version']=='nex-focus/1' and report['control']==source and report['unet']==0
            and report['decoder']==WEIGHTS['taesd_decoder'] and
            [x['tick'] for x in report['frames']]==expected,'different focus take')
    return report,{x['tick']:x for x in report['frames']}


def merge(path,src,trial,out,frame,record):
    from premiere import read_rgb
    validate(trial,record['sha256'])
    base=read_rgb(src)
    current=read_rgb(path)
    corrected=read_rgb(trial)
    protected=(current!=base).any(-1)
    proposal=(corrected!=base).any(-1)
    # The focus operator precedes corneal highlights, jaw and lid edits.
    # Give every directed edit priority with a short, continuous boundary.
    if (protected & cv2.dilate(proposal.astype('uint8'),np.ones((7,7),'uint8')).astype(bool)).any():
        dist=cv2.distanceTransform((~protected).astype('uint8'),cv2.DIST_L2,5)
        corrected=np.rint(base+smooth(dist/3)[...,None]*(corrected-base)).astype(np.int16)
    apply=proposal & ~protected
    result=current.copy()
    result[apply]=corrected[apply]
    changed=(result!=current).any(-1)
    require(not (protected&changed).any(),'focus altered a directed edit')
    record.update(changed=int(changed.sum()),overlap=int((protected&proposal).sum()))
    if not changed.any():
        m.seal(out,path.read_bytes())
        validate(out,frame['sha256'])
        return frame
    buf=io.BytesIO()
    Image.fromarray(result.astype('uint8')).save(buf,format='PNG',compress_level=2)
    m.seal(out,buf.getvalue())
    return dict(frame,sha256=digest(out))
