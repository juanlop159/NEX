"""Measure the camera metric around the chief ray before tracing a wet cornea."""
import json
import subprocess

from chart import HERE,full,np,require
from continuity import ENV,vector
from cap import LINEAR_RGB,coordinates,expose_globe,illuminate,trace
from tear import prepare,window_shadow


def metric(nex,tmp,rows,mode='run'):
    (tmp/'bundle.json').write_text(json.dumps(rows,allow_nan=False))
    raw=subprocess.check_output([nex,mode,HERE/'bundle.nex'],env=ENV,cwd=tmp,timeout=30)
    matrices=np.asarray([vector(line,4) for line in raw.splitlines()]).reshape(len(rows),2,2)
    require(np.isfinite(matrices).all(),'invalid ray bundle')
    return matrices


def fit(grid,ctrl):
    # Least squares over the same four subpixel samples as the original
    # renderer. Decay toward the limbus to avoid eyelid and mesh seams.
    (i,j),_,_,rays=grid
    offsets=np.array([[-1,-1],[1,-1],[-1,1],[1,1]])*.25
    screen=(np.stack([j,i],axis=1)[None,:,:]+offsets[:,None,:]).reshape(-1,2)
    delta=rays-ctrl[6:8]
    weight=np.exp(-np.sum(delta**2,axis=1)/.25)
    weight/=weight.sum()
    x=screen-weight@screen
    normal=x.T@(weight[:,None]*x)
    require(np.linalg.det(normal)>1e-5,'unsupported aperture')
    jac=np.linalg.solve(normal,x.T@(weight[:,None]*delta)).T
    return [*jac.ravel().tolist(),*ctrl[3:6].tolist()]


def adjust(rays,ctrl,matrix):
    center=ctrl[6:8]
    return (rays-center)@matrix.T+center


def pair(lens,k,base,rows,*,stroma=False,arc=None):
    # Rerun the native ray intersections, refraction, two lamps, shadow
    # and tear film. Eyelid coordinates and the fixation point stay put.
    row=lens.rows[k].copy()
    require(row[0]==lens.chart.role and row[11]<=.04 and lens.wet and
            lens.disks is not None,'requires an open eye and a directed gaze')
    if lens.radii is not None:
        row[19]=lens.radii[k]
    field=full(lens.chart.sample(lens.rows[k]))
    eyes=lens.chart.rig['eyes']
    controls=lens.controls[k]
    grids=[coordinates(field,e,f[0],c,True) for e,f,c in zip(eyes,lens.fits,controls)]
    measured=[fit(g,c) for g,c in zip(grids,controls)]
    maps=metric(lens.nex,lens.tmp,measured)
    rows.extend(measured)
    rays=[adjust(g[-1],c,m) for g,c,m in zip(grids,controls,maps)]
    if stroma:
        from stroma import split_trace
        before,hits,lights=split_trace(lens,k,grids,controls,rays,replay=True)
        earlier=lights
    else:
        before,earlier=trace(lens.nex,lens.tmp,[g[-1] for g in grids],controls,
                             stage=(lens.light[k],lens.angles),separate=True)
        hits,lights=trace(lens.nex,lens.tmp,rays,controls,stage=(lens.light[k],lens.angles),separate=True)
    dst=expose_globe(base,field,lens.chart.rig,lens.disks[k],row,lens.chart.style)
    shadow=window_shadow(lens.chart.body,row)
    films=prepare(lens.nex,lens.tmp,dst,field,grids,eyes,controls)
    # Both images share the projection, sclera, shadow and tear film.
    # Rebuild the uncorrected pixels too, so callers can still check
    # the entire optical replay against the original, at each open eye.
    def shade(records,lamps,rims=None):
        rgb,coats=dst.copy(),films
        if rims is not None and any(r.bump is not None and r.bump.any() for r in rims):
            rgb=expose_globe(base,field,lens.chart.rig,lens.disks[k],row,lens.chart.style,rims=rims)
            coats=prepare(lens.nex,lens.tmp,rgb,field,grids,eyes,controls)
        pairs=zip(grids,records,lamps,eyes,lens.fits,coats,lens.shifts[k],strict=True)
        for i,(g,d,refl,e,pigment,film,shift) in enumerate(pairs):
            new=illuminate(LINEAR_RGB[rgb[g[0]]],field,g,d,refl,e,row,lens.light[k],pigment,
                           film,shadow,lens.exposure[k],shift,rim=rims[i] if rims else None)
            rgb[g[0]]=np.rint(255*new**(1/2.2)).astype('uint8')
        return rgb

    original=shade(before,earlier)
    rims=None
    if arc:
        from arc import project
        rims=project(lens,k,arc)
    corrected=original if hits is before and not rims else shade(hits,lights,rims)
    return original,corrected,maps


def render(lens,k,base,rows):
    _,image,maps=pair(lens,k,base,rows)
    return image,maps
