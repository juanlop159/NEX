"""Time five link chains independently and sample the wrist-relative field once."""
import numpy as np
from articulation import interpolate, project
from digit import inverse, skeleton, validate as validate_digit
from worker import integer, require


def validate(job):
    hand = job['hand']
    require('digit' not in job and type(hand) is list and len(hand)==5,'expected five digits')
    for d,name in zip(hand,'TIMRP'):
        require(type(d) is dict and d.get('name')==name,'use thumb through little finger')
        window = d.get('window')
        require(type(window) is list and len(window)==2 and all(integer(v,0,100) for v in window)
                and window[1]-window[0]>=40,'finger window must span at least 40 percent')
        validate_digit(dict(job,digit={k:v for k,v in d.items() if k!='window'}),group=True)


def phase(t,window):
    # The global track is already eased. Local clocks have independent endpoints.
    a,b = window
    return min(1,max(0,(100*t-a)/(b-a)))


def segment_distance(a,b,c,d):
    """Exact projected segment separation, including an interior crossing."""
    def cross(x,y):
        return x[0]*y[1]-x[1]*y[0]
    u,v = b-a,d-c
    det = cross(u,v)
    if det and 0<=cross(c-a,v)/det<=1 and 0<=cross(c-a,u)/det<=1:
        return 0.
    def distance(x,y,e):
        z = x-y
        return np.linalg.norm(z-e*np.clip((z@e)/(e@e),0,1))
    return min(distance(a,c,v),distance(b,c,v),distance(c,a,u),distance(d,a,u))


def plan(nex,tmp,job,t):
    samples,proofs = [],[]
    angle = np.radians(job['joint']['degrees']*t)
    c,s = np.cos(angle),np.sin(angle)
    pivot = np.asarray(job['joint']['pivot'])
    for d in job['hand']:
        u = phase(t,d['window'])
        xyz,proof = skeleton(nex,tmp,d,u)
        xy = xyz[:,:2]
        screen = (xy-pivot)@np.array([[c,s],[-s,c]])+pivot
        require(np.all((screen>=0)&(screen<[job['width'],job['height']])), 'offscreen digit')
        for other,old in zip(job['hand'],samples):
            separation = min(segment_distance(a,b,p,q) for a,b in zip(old,old[1:])
                             for p,q in zip(xy,xy[1:]))
            require(separation>other['radius']+d['radius'],'overlapping finger paths')
        samples.append(xy)
        proofs.append(dict(name=d['name'],phase=u,**proof))
    return proofs


def offsets(xy,hand,proofs):
    # One shared normalized blend. A stationary finger also has ownership,
    # preventing its moving neighbour from pulling its tip along.
    total = np.zeros(xy.shape[:2],dtype='f')
    result = np.zeros_like(xy)
    for d,proof in zip(hand,proofs):
        source = np.asarray(d['points'],dtype='f')
        target = np.asarray(proof['xyz'],dtype='f')[:,:2]
        r = d['radius']
        dist = np.full_like(total,np.inf)
        for a,b in zip(target,target[1:]):
            axis = b-a
            u = np.clip(((xy-a)@axis)/(axis@axis),0,1)
            dist = np.minimum(dist,np.linalg.norm(xy-a-u[...,None]*axis,axis=-1))
        weight = 1/(1+(dist/r)**4)
        result += weight[...,None]*inverse(xy,source,target,r)
        total += weight
    return result/total[...,None]


class Hand:
    def __init__(self,a,tmp,job,track):
        self.hand = job['hand']
        self.proofs = [plan(a.nex,tmp,job,t) for t in track]
        self.track = iter(zip(track[1:],self.proofs[1:]))

    def __call__(self,sampler,a,tmp,joint,t):
        expected,proofs = next(self.track)
        require(t==expected,'hand trajectory out of order')
        base,mask,flow = project(sampler,a,tmp,joint,t)
        y,x = np.indices(flow.shape[:2],dtype='f')
        xy = 8*(np.stack((x,y),axis=2)+flow+.5)
        offset = offsets(xy,self.hand,proofs)/8
        flow += offset
        anchor = np.fromfile(tmp/'anchor.f32',dtype='<f4').reshape(base.shape)
        sample = interpolate(anchor[0],x+flow[:,:,0],y+flow[:,:,1])
        alpha = np.minimum(1,np.linalg.norm(offset,axis=2,keepdims=True)*4)
        return base+alpha*(sample-base),mask,flow
