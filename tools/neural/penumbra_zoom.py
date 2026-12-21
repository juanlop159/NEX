"""Bounded camera correction of an unfinished text-only DPM++ trajectory."""
import subprocess
import numpy as np
from dupla import HERE, fingerprint, vector, require, digest


def kernel(nex, tmp, box):
    raw=subprocess.check_output([nex,'run',HERE/'penumbra_zoom.nex',*map(str,box[:3])],
                                cwd=tmp,timeout=30)
    rows=np.asarray([vector(line,64) for line in raw.splitlines()],dtype='<f4')
    require(rows.shape==(128,64) and np.isfinite(rows).all() and
            np.max(abs(rows.sum(axis=1)-1))<2.e-6,'invalid lens kernel')
    return rows


def transform(nex, tmp, states, box):
    rows=kernel(nex,tmp,box)
    h,v=np.split(rows,2)
    # Operate identically on current state and prior prediction at each sigma.
    # This is a resampled trajectory, not a fresh diffusion solve.
    channels=np.moveaxis(states,-1,-3)
    data=np.ascontiguousarray(np.moveaxis((v@channels)@h.T,-3,-1),dtype='<f4')
    require(data.shape==states.shape and np.isfinite(data).all(),'invalid reframed prefix')
    return data,dict(face=box,source=fingerprint(states),kernel=fingerprint(rows),
                     result=fingerprint(data))


def proposed(path,nex):
    from fit import boxes, solve, Reject
    proposals=boxes(path)
    box=proposals['face']
    require(140<=box[2]<248,'camera requires a small frontal face')
    try:
        solve(nex,path,proposals)
    except Reject as exc:
        if str(exc)=='eye distance':
            return box
        raise
    raise ValueError('camera requires a rejected eye distance')


def register(host,states,spec,nex,output,tmp):
    from orilla_state import locate
    from fit import Reject
    try:
        mask,eye,_=locate(host,states,spec,nex,output)
        return states,mask,eye,None
    except Reject as exc:
        if str(exc)!='eye distance':
            raise
    # No retry on ambiguous faces, weak evidence, or a small image margin.
    # Recover at most once and rerun the unchanged face, eye and contour gates.
    first=output/'estimate.png'
    box=proposed(first,nex)
    first.rename(output/'wide.png')
    adjusted,proof=transform(nex,tmp,states,box)
    mask,eye,_=locate(host,adjusted,spec,nex,output)
    return adjusted,mask,eye,proof


def validate(meta,folder,nex):
    import tempfile
    from pathlib import Path
    record=meta['camera']
    require(type(record) is dict and set(record)=={'close','original','zoom'} and
            type(record['close']) is bool and type(record['original']) is str and
            len(record['original'])==64 and all(c in '0123456789abcdef' for c in record['original']),
            'invalid camera metadata')
    proof=record['zoom']
    if proof is None:
        require(record['original']==meta['prefix'],'inconsistent prefix')
        return False
    require(record['close'] and type(proof) is dict and
            set(proof)=={'face','source','kernel','result'} and
            proof['source']==record['original'] and proof['result']==meta['prefix'] and
            proof['source']!=proof['result'],'inconsistent camera transform')
    image=folder/'wide.png'
    require(not image.is_symlink() and image.is_file() and image.stat().st_size<=2**20 and
            digest(image)==meta['files']['wide.png'],'wrong camera evidence')
    box=proposed(image,nex)
    with tempfile.TemporaryDirectory(prefix='penumbra-') as tmp:
        require(box==proof['face'] and fingerprint(kernel(nex,Path(tmp),box))==proof['kernel'],
                'camera projection mismatch')
    return True


def expose(host,samplers,states,fields,light):
    """Resolve the enlarged latent in the scene trajectory before pose sampling."""
    import time
    from orilla_state import advance
    a,b=samplers
    mask,fresh,gain,clock=fields
    x=(mask*a.noise+fresh*b.noise)*float(b.grid[0])
    prev=np.zeros_like(x)
    initial=fingerprint(x)
    trace=[]
    for i,(_,intensity) in enumerate(clock):
        begin=time.monotonic()
        index=2 if i<7 else 1
        x,prev=advance(host,b,index,i,x,prev)
        raw=fingerprint(x)
        if i<7:
            offset=light*gain*float(intensity)
            if i<6:
                target,history=states[i,0:1],states[i,1:2]
            else:
                # Fresh full-resolution noise, at the next sigma. The camera
                # transform blurs the original independent noise samples.
                history=states[-1,1:2]
                target=history+a.noise*float(b.grid[i+1])
            x=x*(1-mask)+(target+offset)*mask
            prev=prev*(1-mask)+(history+offset)*mask
        if i==15:
            checkpoint=x.copy(),prev.copy()
        trace.append(dict(step=i+1,context=index,projection=float(i<7),raw=raw,
                          state=fingerprint(x),seconds=time.monotonic()-begin))
    return x,dict(initial=initial,trace=trace),checkpoint
