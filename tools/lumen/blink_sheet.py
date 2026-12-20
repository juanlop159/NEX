"""Lossless blink pairs from the real rendered RGB, before inter-frame compression."""
import hashlib
import json
import subprocess

from chart import HERE,Image,digest,np,require
from continuity import ENV,vector


def boxes(nex,tmp,groups,mode='run'):
    require(mode in ('run','interpret'),'invalid layout engine')
    (tmp/'boxes.json').write_text(json.dumps(groups,allow_nan=False))
    raw=subprocess.check_output([nex,mode,HERE/'blink_sheet.nex'],cwd=tmp,env=ENV,timeout=30)
    result=[tuple(map(int,vector(row,4))) for row in raw.splitlines()]
    require(len(result)==len(groups),'missing review crop')
    for (l,t,r,b),items in zip(result,groups):
        require(all(0<=l<=x<u<=r<=704 and 0<=t<=y<v<=b<=396 for x,y,u,v in items),
                'clipped review frame')
    return result


def pair(folder,labels,receipts,focus,k):
    result=[]
    for label in labels:
        doc=receipts[focus,label]
        path=folder/str(focus)/label/f"part_{k-doc['first']:03d}.png"
        with Image.open(path,formats=['PNG']) as im:
            require(im.mode=='RGB' and im.size==(704,396),'invalid comparison frame')
            require(hashlib.sha256(im.tobytes()).hexdigest()==doc['rgb'][str(k)],
                    'changed comparison frame')
            result.append(np.asarray(im))
    return result


def sheet(nex,tmp,labels,receipts,changes):
    programs={p.name:digest(p) for p in (HERE/'blink_sheet.py',HERE/'blink_sheet.nex')}
    groups=[]
    for focus,ticks in changes:
        group=[]
        for k in ticks:
            a,b=pair(tmp,labels,receipts,focus,k)
            y,x=np.nonzero(np.any(a!=b,axis=-1))
            require(x.size>0,'empty comparison')
            group.append([int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)])
        groups.append(group)
    bounds=boxes(nex,tmp,groups)
    # A dark gutter separates columns. Each block uses one material view
    # and native pixel scale, even when consecutive blinks have different sizes.
    border=4
    width=max(r-l for l,t,r,b in bounds)
    height=sum((b-t)*len(ticks) for (_,ticks),(l,t,r,b) in zip(changes,bounds))
    height+=border*(len(bounds)-1)
    require(height<=8192 and width*height<=5_000_000,'review too large')
    image=Image.new('RGB',(2*width+border,height),(21,21,21))
    index=[]
    row=0
    for (focus,ticks),(l,t,r,b) in zip(changes,bounds):
        left=(width-(r-l))//2
        for k in ticks:
            for i,rgb in enumerate(pair(tmp,labels,receipts,focus,k)):
                image.paste(Image.fromarray(rgb[t:b,l:r]),(left+i*(width+border),row))
            index.append([focus,k,l,t,r,b,left,row])
            row+=b-t
        row+=border
    path=tmp/'ojos.png'
    image.save(path,compress_level=2)
    docs=[(str(k),tag,digest(tmp/str(k)/tag/'receipt.json')) for k,_ in changes for tag in labels]
    info=dict(version='nex-blink-sheet/1',columns=labels,stride=width+border,
              fields=['focus','tick','x0','y0','x1','y1','left','row'],rows=index,
              receipts=docs,programs=programs,sha256=digest(path),size=image.size)
    (tmp/'ojos.json').write_text(json.dumps(info,separators=(',',':'))+'\n')
