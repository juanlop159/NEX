"""Carry the full head lighting across the lips, by projected depth and rest-space meridian."""
from chart import cv2,full,np,require,smooth


def face_weight(chart,row,arc):
    # Use the depth of the animated head, excluding the separate neck
    # and shoulder meshes. UV outside this silhouette can be extrapolated.
    uv=full(chart.sample(row)[...,:2])
    body=chart.body
    ids=body.raster.ids
    head=full(((ids>0)&(ids<=body.raster.ends[0])).astype('f'))
    cover=smooth((cv2.GaussianBlur(head,(0,0),2)-.5)*2)
    mesh=body.mesh
    x,v=mesh.local(uv[...,0]+body.offset,uv[...,1])
    nx,ny=mesh.rig['nose'][:2]
    mx,my=mesh.rig['mouth'][:2]
    _,nose=mesh.local(nx+body.offset,ny)
    cx,lip=mesh.local(mx+body.offset,my)
    require(0<nose<lip and lip==body.lip,'invalid nose or lip placement')
    # collar.nex measures sin(angle) on orbit/shell.nex. Interpolate
    # its front half around the chin axis rather than in screen space.
    width=np.interp(v,mesh.py,mesh.width)
    side=abs(x-cx)/np.maximum(width,1e-5)
    rim=np.interp(np.arcsin(np.minimum(side,1))/.015,np.arange(161),arc[160:])
    # Carry the light field of the whole head above the mouth. Fade
    # to lateral support at the first moving row of jaw.nex.
    return cover*smooth((v-.5*nose)/(.5*nose))*(1-smooth((v-lip)/.20)*(1-rim))


def relight(chart,material,view,k,row,arc,whole,mesh,limited):
    # Both branches are rendered in the same camera with the same pigment
    # and lamps. Neither includes a directed eye pass yet.
    prior=chart.body.mesh
    chart.body.mesh=mesh
    try:
        painted,_=material.frame(whole,k)
        lit,_=view.frame(painted,row,k)
        weight=face_weight(chart,row,arc)
    finally:
        chart.body.mesh=prior
    return np.rint(limited+weight[...,None]*(lit.astype(float)-limited)).astype('uint8')
