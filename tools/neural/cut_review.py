"""Observe saved RGB and landmark data. No latent, guide displacement or identity model."""
from pathlib import Path

import numpy as np
from PIL import Image

from depth_keys import publish
from portrait_cast import manifest
from portrait_review import frame, locate, observations
from render import digest
from worker import require


def luma(file):
    with Image.open(file) as im:
        require(im.size==(512,512), 'unexpected size')
        return np.asarray(im.convert('L'),dtype='f')


def face(doc):
    faces = manifest(doc)['faces']
    require(len(faces)==1,'missing or multiple faces')
    return faces[0]


def paired(base, other, a, b):
    """Match only eye centres. Evaluate held-out points and skin in the resulting frame."""
    def basis(f):
        left,right = [np.mean(f[key],axis=0)*512 for key in ('leftEye','rightEye')]
        dx,dy = right-left
        require(dx>20,'invalid baseline')
        return (left+right)/2,np.array([[dx,dy],[-dy,dx]])
    p,u = basis(a)
    q,v = basis(b)
    def points(f):
        return np.concatenate([f['nose'],f['outerLips']])*512
    predicted = (points(a)-p)@np.linalg.inv(u)@v+q
    error = np.linalg.norm(predicted-points(b),axis=1).mean()/np.linalg.norm(v[0])
    y,x = np.mgrid[0:36,0:72]
    samples = np.stack([x/80-.45,y/80+.18],-1)

    def patch(img,o,m):
        x,y = (samples@m+o).transpose(2,0,1)
        require(x.min()>=0 and y.min()>=0 and x.max()<511 and y.max()<511,'face outside frame')
        i,j = x.astype(int),y.astype(int)
        return ((img[j,i]*(1-x+i)+img[j,i+1]*(x-i))*(1-y+j)
                +(img[j+1,i]*(1-x+i)+img[j+1,i+1]*(x-i))*(y-j))

    s,t = patch(base,p,u),patch(other,q,v)
    require(s.std()>0 and t.std()>0,'flat texture')
    return dict(landmark_error=float(error),texture_r=float(np.corrcoef(s.ravel(),t.ravel())[0,1]))


def place(base,free,cut,edge):
    reference = luma(base/'subject.png')
    a = face(base/'obs.json' if (base/'obs.json').is_file() else base/'registration.json')
    f,c = [manifest(d/'scene.json') for d in (free,cut)]
    require(f['free'] and not c['free'] and f['spec']['job']==c['spec']['job'] and
            all(f[k]==c[k] for k in ('actor','source','weights','nex','backend','noise','unet','tokenization'))
            and c['actor']==digest(base/'actor.json'),'unmatched comparison')
    result = {}
    for name,folder,doc in [('free',free,f),('conditioned',cut,c)]:
        require(digest(folder/'scene.png')==doc['png'], 'altered comparison')
        target = luma(folder/'scene.png')
        result[name] = paired(reference,target,a,face(folder/'obs.json'))
        result[name]['edge_mae'] = float(np.abs(reference[edge]-target[edge]).mean())
    return result


def lower(points):
    p = np.array(points)*512
    left,right = p[p[:,0].argmin()],p[p[:,0].argmax()]
    v = right-left
    return float(np.max((p-left)@[-v[1],v[0]])/np.linalg.norm(v))


def specular(raw,lit,x,y,r,h):
    # Positive residual relative to the same frame without the optical layer.
    sl = np.s_[round(y-h):round(y+h+1),round(x-.67*r):round(x+.67*r+1)]
    response = np.maximum(lit[sl]-raw[sl]-55,0)**2
    require(response.sum()>0,'no isolated highlight')
    grid = np.indices(response.shape)
    return [float((response*g).sum()/response.sum()+o+.5)
            for o,g in zip([sl[1].start,sl[0].start],grid[::-1])]


def eyes(root,actor):
    paths = [root/(actor+'-'+k) for k in ('key','flip','flat')]
    lit,flip,flat = [manifest(p/'take.json')['inputs'] for p in paths]
    require(dict(lit,dry=True)==flat and dict(lit,light=[.56,-.38])==flip and
            lit['score']['still'] and not lit['wind'], 'optical control changed')
    obs = observations(paths[0])
    result = {}
    for side,(x,y,r,h,_) in zip(('leftEye','rightEye'),lit['rig']['eyes']):
        rows = []
        for k in (0,16,42):
            key,reverse,raw = (frame(p,k) for p in paths)
            def sample(img):
                return specular(raw,img,x,y,r,h)
            dx = locate(frame(paths[2],0),raw,x,y,round(.33*r),round(.49*h),round(.43*r),3)[0]
            rows.append(dict(tick=k,glint=sample(key),reversed=sample(reverse),texture_dx=dx,
                             lower=lower(obs[k][side]) if obs[k] else None))
        result[side]=rows
    return result


def hair(root):
    ref,air = root/'sol-key',root/'air'
    a,b = [manifest(p/'take.json')['inputs'] for p in (ref,air)]
    require(dict(a,wind=.94)==b and not a['wind'] and a['score']['still'], 'wrong wind control')
    rows = []
    for k in range(65):
        u,v = frame(ref,k),frame(air,k)
        moves = [locate(u,v,x,y,8,8,15,3)[0] for x,y in [(344,108),(412,302),(388,458)]]
        cheek = float(abs(u[221:278,174:281]-v[221:278,174:281]).max())
        background = float(abs(u[100:300,5:58]-v[100:300,5:58]).max())
        rows.append([k,*moves,cheek,background])
    series = np.array(rows)
    corr = [float(np.corrcoef(series[5:54,2],series[5+k:54+k,3])[0,1]) for k in range(-5,6)]
    return dict(samples=rows,peak=np.max(abs(series[:,1:]),axis=0).tolist(),
                lag=int(np.argmax(corr)-5),correlations=corr)


def video(path):
    doc = manifest(path/'take.json')
    obs = observations(path)
    n = len(doc['frames'])
    require(not doc['preview'] and set(obs)==set(range(n)) and
            digest(path/'motion.avi')==doc['movie_sha256'],'incomplete film')
    start = frame(path,0)
    samples = []
    for k,r in enumerate(doc['frames']):
        require(r['tick']==k and digest(path/f'frame_{k:03d}.png')==r['sha256'],'changed frame')
        samples.append(paired(start,frame(path,k),obs[0],obs[k]) if obs[0] and obs[k] else None)
    return dict(samples=samples,missing=[i for i,r in enumerate(samples) if not r])


if __name__=='__main__':
    import sys
    root,cedar = map(Path,sys.argv[1:])
    sol = root/'close1721'
    sites = {k:place(sol,root/(k+'-free'),root/k,np.s_[60:350,:48]) for k in ('port','night')}
    sites['books']=place(cedar,root/'stacks-free',root/'books',np.s_[20:290,400:480])
    print('places',sites)
    print('wind')
    air = hair(root)
    print(air['peak'],air['lag'])
    gaze = {}
    for key in ['sol','iris','cedar']:
        gaze[key]=eyes(root,key)
        print(key,gaze[key])
    films={}
    for key in ['garden','port','night','cedar-film']:
        f = films[key] = video(root/key if key=='cedar-film' else root/'movie'/key)
        print(key,len(f['missing']),np.min([v['texture_r'] for v in f['samples'] if v]))
    dest = root/'assessment.json'
    require(not dest.exists() and not dest.is_symlink(),'assessment exists')
    publish(dest,dict(places=sites,air=air,gaze=gaze,films=films))
