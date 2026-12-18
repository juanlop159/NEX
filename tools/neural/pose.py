"""Measure open-hand geometry on Apple Vision output. No biometric matching."""
import json
import math
from pathlib import Path
import subprocess

FINGERS = ['TCMC TMP TIP TTIP'] + [f'{f}MCP {f}PIP {f}DIP {f}TIP' for f in 'IMRP']


def observe(binary, files):
    raw = subprocess.check_output([str(binary.resolve()), *map(str, files)],
                                  text=True, timeout=120)
    frames = [json.loads(line) for line in raw.splitlines()]
    if [d['file'] for d in frames] != [Path(f).name for f in files]:
        raise ValueError('landmark results out of order')
    return frames


def open_hand(observation, width, height):
    hands = observation['hands']
    if len(hands) != 1:
        return dict(flags=['expected-one-hand'], detected=len(hands))
    hand = hands[0]
    chains = [s.split() for s in FINGERS]
    names = ['WRI'] + sum(chains, [])
    points = {k:hand.get('VNHLK'+k, {}) for k in names}
    visible = [k for k in names if points[k].get('confidence', 0) >= .55]
    if len(visible) != len(names):
        return dict(flags=['uncertain-joints'], visible=len(visible))
    p = {k:(v['x']*width,v['y']*height) for k,v in points.items()}
    scale = math.dist(p['IMCP'],p['PMCP'])
    if scale < .08*min(width,height):
        return dict(flags=['small-or-edge-on'])
    flags = []
    ratios, tips = [], []
    for chain in chains:
        a,b,c,d = [p[k] for k in chain]
        tips.append(d)
        lengths = [math.dist(x,y) for x,y in ((a,b),(b,c),(c,d))]
        ratios.append(math.dist(a,d)/max(1e-8,sum(lengths)))
        if min(lengths) < .04*scale or max(lengths) > 1.1*scale:
            flags.append('segment-length')
        if not (.025*width < d[0] < .975*width and .025*height < d[1] < .975*height):
            flags.append('tip-near-edge')
    gap = min(math.dist(a,b) for i,a in enumerate(tips) for b in tips[i+1:])/scale
    if gap < .20:
        flags.append('overlapping-tips')
    if min(ratios[1:]) < .86:
        flags.append('curled-finger')
    # A flat open pose should keep ordered fingertips along the palm axis.
    axis = [(b-a)/scale for a,b in zip(p['IMCP'],p['PMCP'])]
    projections = [sum(a*b for a,b in zip(t,axis)) for t in tips[1:]]
    if any(b <= a for a,b in zip(projections,projections[1:])):
        flags.append('finger-order')
    return dict(flags=sorted(set(flags)), visible=len(visible),
                min_tip_gap=round(gap,3), extension=[round(v,3) for v in ratios])


def silhouette(point, rgb):
    """Cross-sections of the four upright fingers. Only for flat, high contrast poses."""
    import numpy as np
    height,width = rgb.shape[:2]
    bases = np.array([point(k+'MCP') for k in 'IMRP'])
    tips = np.array([point(k+'TIP') for k in 'IMRP'])
    origin = bases.mean(axis=0)
    scale = np.linalg.norm(bases[0]-bases[-1])
    forward = tips[1:3].mean(axis=0)-origin
    forward /= max(1e-6,np.linalg.norm(forward))
    side = np.array([-forward[1],forward[0]])
    if min((tips-origin)@forward) < .55*scale:
        return dict(flags=['unexpected-finger-direction'],sections=[])
    counts = []
    aligned = 0
    # A predicted joint can land on an extra digit. Require four distinct
    # foreground runs, one per projected finger, at two independent heights.
    for level in (.45,.60,.75,.90):
        middle = origin+forward*level*scale
        if min((tips-middle)@forward)<0:
            continue
        line = middle+np.linspace(-1.25,1.25,251)[:,None]*scale*side
        x,y = np.rint(line).astype(int).T
        inside = (x>=0)&(x<width)&(y>=0)&(y<height)
        row = rgb[y.clip(0,height-1),x.clip(0,width-1)].astype(float)
        a = (middle-bases)@forward/np.maximum(1e-6,(tips-bases)@forward)
        projected = ((bases+(tips-bases)*a[:,None])-middle)@side/scale
        labels = np.rint(projected*100+125).astype(int)
        if labels.min()<0 or labels.max()>250 or not inside[labels].all():
            continue
        # Relative to the four local samples, with no fixed skin colour.
        diff = np.linalg.norm(row[:,None]-row[labels],axis=-1).min(axis=1)
        fg = np.convolve(((diff<60)&inside).astype(float),np.ones(5),'same')>=3
        bounds = np.flatnonzero(np.diff(np.r_[False,fg,False]))
        runs = [(l,r) for l,r in bounds.reshape(-1,2) if r-l>=7]
        counts.append(len(runs))
        if len(runs)==4 and all(l<=p<r for (l,r),p in zip(runs,sorted(labels))):
            aligned += 1
    return dict(flags=[] if aligned>=2 else ['uncertain-silhouette'],
                sections=counts, aligned=aligned)


def assess(observation, file, width, height):
    # Vision can predict two tips even when there is no visible gap. For a
    # spread pose on a contrasting background, also test the distal silhouette.
    from PIL import Image
    import numpy as np
    stats = open_hand(observation, width, height)
    if stats['flags']:
        return stats
    with Image.open(file) as image:
        rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    if rgb.shape[:2] != (height,width):
        raise ValueError('canvas mismatch')
    hand = observation['hands'][0]

    def point(name):
        a = hand['VNHLK'+name]
        return np.array([a['x']*width, a['y']*height])

    def sample(pos):
        x,y = np.clip(np.rint(pos).astype(int),1,[width-2,height-2])
        return np.median(rgb[y-1:y+2,x-1:x+2],axis=(0,1))

    # Use the shorter finger to set a common height on each adjacent pair.
    # Do not assume any specific skin colour or background hue.
    gaps = []
    for first,second in zip('IMR','MRP'):
        a,b = point(first+'TIP'),point(second+'TIP')
        u,v = point(first+'PIP'),point(second+'PIP')
        axis = (u-a)+(v-b)
        axis /= max(1e-6,np.linalg.norm(axis))
        span = min((u-a)@axis,(v-b)@axis)
        scores = []
        for fraction in (.2,.35,.5):
            level = max(a@axis,b@axis)+span*fraction
            l = a+(u-a)*min(1.,(level-a@axis)/max(1e-6,(u-a)@axis))
            r = b+(v-b)*min(1.,(level-b@axis)/max(1e-6,(v-b)@axis))
            ca,cb = sample(l),sample(r)
            scores.append(max(min(np.linalg.norm(col-ca),np.linalg.norm(col-cb))
                              for col in (sample(l+(r-l)*t) for t in np.linspace(.25,.75,9))))
        gaps.append(round(float(np.median(scores)),2))
    if min(gaps) < 45:
        stats['flags'].append('gap-not-visible')
    stats['gap_contrast'] = gaps
    evidence = silhouette(point,rgb)
    stats['flags'].extend(evidence.pop('flags'))
    stats.update(evidence)
    return stats


def search(job, seeds, destination, render, measure):
    """Bounded loop for a single spread hand. Save every attempt, never auto-approve."""
    if not 1 <= len(seeds) <= 4 or len(set(seeds)) != len(seeds) or job['regions']:
        raise ValueError('one to four distinct seeds, base image only')
    destination.mkdir(parents=True, exist_ok=False)
    attempts = []
    for i,seed in enumerate(seeds):
        folder = destination/f'attempt-{i+1}'
        render(dict(job, seed=seed), folder)
        stats = measure(folder/'image.png', job['width'], job['height'])
        attempts.append(dict(seed=seed,folder=folder.name,**stats))
        report = dict(attempts=attempts, decision='review' if not stats['flags'] else 'no-match')
        (destination/'search.json').write_text(json.dumps(report,indent=2)+'\n')
        if not stats['flags']:
            break
    return report


if __name__ == '__main__':
    import argparse
    import tempfile
    from worker import run, parse_job
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','out','nex','weights','landmarks'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--backend',choices=['cpu','metal'],required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    a = p.parse_args()
    if not __debug__ or a.job.stat().st_size > 8192 or not a.landmarks.is_file():
        p.error('enable assertions and provide a job plus compiled landmark tool')
    spec = json.loads(a.job.read_bytes())
    for seed in a.seeds:
        parse_job(dict(spec,seed=seed))

    def render(j, folder):
        with tempfile.TemporaryDirectory() as d:
            run(argparse.Namespace(**{**vars(a),'out':folder}),j,Path(d))

    def measure(file,w,h):
        return assess(observe(a.landmarks,[file])[0],file,w,h)

    print(json.dumps(search(spec,a.seeds,a.out,render,measure)))
