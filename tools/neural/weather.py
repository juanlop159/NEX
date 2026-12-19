"""Damped strand guides in neural feature space. A separate optical pass for the cornea."""
import os
import subprocess

import numpy as np

from articulation import interpolate
from attention import lens, validate
from parallax import numbers, relief, smooth
from render import HERE, vector
from worker import require


def binding(rig, style, shift):
    """A style is calibrated in rest coordinates, independent of the next cut."""
    validate(rig)
    require(type(style) is dict and set(style)=={'eyes','locks','seed','pigment'}
            and style['seed']==rig['job']['seed'], 'wrong styling')
    require(numbers(style['pigment'],[(0,1)]*4), 'iris pigment and mix')
    require(type(style['eyes']) is list and len(style['eyes'])==2, 'two optical centres')
    for p,(x,y,r,h,_) in zip(style['eyes'],rig['eyes']):
        require(numbers(p,[(x-.5*r,x+.5*r),(y-h,y+h),(.23*r,.65*r)]), 'iris calibration')
    locks = style['locks']
    require(type(locks) is list and len(locks)<=12, 'guide count')
    for lock in locks:
        require(type(lock) is dict and set(lock)=={'curve','width','travel','phase'}
                and numbers([lock['width'],lock['travel'],lock['phase']],[(12,72),(0,15),(-6,6)])
                and lock['travel']<=.45*lock['width'], 'strand support')
        curve = lock['curve']
        require(type(curve) is list and 2<=len(curve)<=10 and
                all(numbers(p,[(0,512)]*2) and all(0<=u+d<=512 for u,d in zip(p,shift))
                    for p in curve) and all(b[1]-a[1]>=16 for a,b in zip(curve,curve[1:])),
                'ordered root to tip')
    def translate(p):
        return [p[0]+shift[0],p[1]+shift[1],*p[2:]]
    moved = dict(rig, eyes=list(map(translate,rig['eyes'])), mouth=translate(rig['mouth']),
                 nose=translate(rig['nose']))
    validate(moved)
    return moved


def breeze(nex, n, fps, wind, phase):
    raw = subprocess.check_output([str(nex.resolve()),'run',str(HERE/'breeze.nex'),
                                   *map(str,[n,fps,wind,phase])],
                                  env=dict(os.environ,NEX_NO_UPDATE='1'),timeout=30)
    data = np.stack([vector(line,3) for line in raw.splitlines()])
    require(data.shape==(n,3) and not data[[0,-1]].any() and np.max(abs(data))<2.5, 'wind samples')
    return data.astype('f')


def strands(nex, n, fps, wind, style, rig, shift):
    """Interpolate the three degrees of freedom along each guide, with a pinned root."""
    y,x = np.indices((256,256),dtype='f')*2+1
    guard = np.ones_like(x)
    for cx,cy,r,h,roll in rig['eyes']:
        guard *= smooth((((x-cx)/r)**2+((y-cy)/(2*h))**2-1.65)/1.6)
    cx,cy,r,roll = rig['mouth']
    guard *= smooth((((x-cx)/r)**2+((y-cy)/r)**2-1.6)/1.5)
    fields,signals = [],[]
    for lock in style['locks']:
        px,py = (np.array(lock['curve'])+shift).T
        t = np.clip((y-py[0])/(py[-1]-py[0]),0,1)
        axis = np.interp(y,py,px).astype('f')
        width = lock['width']
        support = smooth((1.65-abs(x-axis)/width)/1.25)*smooth((py[-1]+width-y)/width)*guard
        signal = breeze(nex,n,fps,wind,lock['phase'])
        fields.append((support,lock['travel'],t))
        signals.append(signal)
    total = np.maximum(1,sum(f[0] for f in fields))
    def displacement(k):
        result = np.zeros_like(x)
        for (support,travel,t),signal in zip(fields,signals):
            w = np.interp(t,[0.,1/3,2/3,1.],[0.,*signal[k]]).astype('f')
            result += support*travel*w
        result /= total
        # Spread large tip motion into the surrounding strands, avoiding
        # compression where adjacent guides have different phases.
        for axis,radius in ((0,3),(1,7)):
            z = np.swapaxes(result,0,axis)
            pad = np.pad(z,((radius,radius),(0,0)),mode='edge')
            kernel = np.exp(-.5*(np.arange(-radius,radius+1)/(radius*.6))**2)
            z[:] = sum(float(w)*pad[i:i+len(z)] for i,w in enumerate(kernel/kernel.sum()))
        result *= guard
        require(np.max(np.diff(result,axis=1))<.82, 'folded strand field')
        return result
    return displacement


def blow(field, dx):
    inside = dx!=0
    if not inside.any():
        return field
    y,x = np.nonzero(inside)
    result = field.copy()
    result[inside] = interpolate(field,x-.5*dx[inside],y)
    return result


def optical_centres(rig, style, shift, row, light, still):
    # A specular normal bisects directions to the distant source and observer.
    # The centre of curvature travels less than the iris on the globe.
    direction = np.array([*light,1.])
    half = direction/np.linalg.norm(direction)+np.array([0.,0.,1.])
    half /= np.linalg.norm(half)
    spec,view = lens(rig,row)
    for (x,y,r,h,roll),eye in zip(rig['eyes'],style['eyes']):
        iris = np.array(eye[:2])+shift
        radius = eye[2]
        c,s = np.cos(roll),np.sin(roll)
        basis = np.array([[c,-s],[s,c]])
        move = basis@(1.14*r*np.sin(np.radians(row[:2])))
        normal = half[:2]*radius*1.26
        points = np.array([[x,y],iris+move,iris+.36*move+normal])
        if not still:
            u,v,_,_ = relief(*points.T,view,spec)
            points = np.stack([u,v],axis=1)
        yield points, radius, r, h, c, s


def illuminate(rgb, rig, style, shift, row, light, still):
    """Window reflection limited by the live lid gap. Return a fresh frame."""
    if row[8]>=.86:
        return rgb
    result = rgb.copy()
    for points,radius,r,h,c,s in optical_centres(rig,style,shift,row,light,still):
        (cx,cy),(ix,iy),(gx,gy) = points
        x0,x1 = max(0,int(cx-r-2)),min(512,int(cx+r+3))
        y0,y1 = max(0,int(cy-r-2)),min(512,int(cy+r+3))
        y,x = np.mgrid[y0:y1,x0:x1].astype('f')+.5
        u,v = (x-cx)*c+(y-cy)*s,(y-cy)*c-(x-cx)*s
        opening = h*np.maximum(0,1-(u/r)**2)
        top = -opening*(1-.21*row[5]-1.85*row[8])
        bottom = opening*(1-.47*row[5]-.08*row[6])
        visible = smooth((v-top)/1.6)*smooth((bottom-v)/1.6)*(1-smooth(row[8]/.86))
        # Attenuate the moving baked-in glint in the iris only.
        patch = result[y0:y1,x0:x1]
        core = smooth((1-((x-ix)**2+(y-iy)**2)/radius**2)/.52)
        highlight = smooth((np.min(patch,axis=-1)-.28)/.48)
        patch *= (1-.56*visible*core*highlight)[...,None]
        # Retain the generated iris texture through a soft pupil, limbal rim and
        # upper lid shadow. Perspective foreshortening follows the gaze.
        ax = (x-ix)/(radius*np.cos(np.radians(row[0])))
        ay = (y-iy)/(radius*np.cos(np.radians(row[1])))
        rho = np.hypot(ax,ay)
        angle = np.arctan2(ay,ax)
        pupil = smooth((.49-rho)/.22)
        rim = np.exp(-((rho-.92)/.112)**2)
        fibre = np.sin(29*angle+2.8*rho)*np.sin(13*angle-4.8*rho)
        iris = visible*smooth((1.11-rho)/.23)
        tone = (.21+.19*smooth(ay+.61)+.07*fibre)*(1-.60*rim)
        pigment = tone[...,None]*np.array(style['pigment'][:3],dtype='f')
        patch += (style['pigment'][3]*iris)[...,None]*(pigment-patch)
        patch += (iris*(.87*pupil+.17*rim))[...,None]*(.035-patch)
        sx,sy = max(.76,radius*.084),max(.60,radius*.059)
        d = ((x-gx)/sx)**2+((y-gy)/sy)**2
        alpha = visible*(.80*np.exp(-.52*d)+.09*np.exp(-.095*d))
        patch += alpha[...,None]*(np.array([1.,.978,.928],dtype='f')-patch)
    return result
