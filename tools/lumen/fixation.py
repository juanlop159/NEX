"""Opt-in directing cues, anchored to the actor and the original timeline."""
import json
import re
import subprocess


def options(parser,group):
    group.add_argument('--mirada',metavar='SCORE',
                       help='escena or comma-separated cerca@acento,camara@156,p8/0/1@regreso:70 '
                            '(frame, range, acento or regreso, optional reflected percentage, pDEPTH[/X/Y] in eye spacings)')
    parser.add_argument('--reflejo',type=int,metavar='0..100',
                        help='percent of reflected lamp radiance for --mirada, default 100')


def mark_option(parser):
    parser.add_argument('--fijar',metavar='D[/X/Y]',
                        help='both actors look at a mark on their return, lead also at the accent')


def dialogue(parser,point):
    if not re.fullmatch(r'[1-9][0-9]?(?:/-?[0-4]/-?[0-2])?',point):
        parser.error('expected a mark such as 8 or 10/1/0')
    back=f'p{point}@regreso:65'
    return f'p{point}@acento,{back}',back


def parse(parser,a):
    if a.mirada is None:
        if a.reflejo is not None:
            parser.error('--reflejo requires --mirada')
        return
    power=a.reflejo if a.reflejo is not None else 100
    if not 0<=power<=100:
        parser.error('reflection percentage must be 0..100')
    score=a.mirada
    if score=='escena':
        a.mirada=dict(start=-1,stop=-1,reflection=power)
    else:
        if len(score)>300 or score.count(',')>=12:
            parser.error('expected at most twelve cues')
        events=[]
        marks=[]
        for item in score.split(','):
            match=re.fullmatch(r'(camara|cerca|p[1-9][0-9]?(?:/-?[0-4]/-?[0-2])?)@(acento|regreso|[0-9]{1,3}(?:-[0-9]{1,3})?)(?::([0-9]{1,3}))?',item)
            if not match:
                parser.error('use escena or e.g. p8@acento,p12/1/0@regreso:70')
            kind,mark,light=match.groups()
            mark3d=[]
            if kind.startswith('p'):
                depth,*xy=map(int,kind[1:].split('/'))
                x,y=xy or (0,0)
                if not (5<=depth<=80 and 4*(x*x+y*y)<=depth*depth):
                    parser.error('use p5 to p80 with lateral distance at most half the depth')
                mark3d=[x,y,depth]
            marks.append(mark3d)
            level=power if light is None else int(light)
            if level>100:
                parser.error('reflection percentage must be 0..100')
            if '-' in mark:
                start,stop=map(int,mark.split('-'))
                if not (0<=start and start+8<=stop<=279):
                    parser.error('camera interval needs at least nine frames within 0..279')
                anchor=0
            elif mark.isdecimal():
                start,stop,anchor=int(mark),-1,1
                if not 10<=start<=269:
                    parser.error('centre needs ten frames on either side')
            else:
                start,stop,anchor=-1,-1,2 if mark=='acento' else 3
            events.append([int(kind=='cerca'),anchor,start,stop,level])
        if len(events)==1 and not anchor and light is None and not marks[0]:
            a.mirada=dict(start=start,stop=stop,reflection=power)
            if kind=='cerca':
                a.mirada['near']=True
        else:
            a.mirada=dict(events=events,reflection=power)
            if any(marks):
                a.mirada['points']=marks
    a.wet=True


def resolve(nex,tmp,rows,role,sample,cue,mode='run'):
    """Resolve named cues once against the verified actor, cuts, lids and PCM clock."""
    from chart import HERE,require
    from continuity import ENV,vector
    if not cue or 'events' not in cue:
        return cue
    plan=[rows[:,[0,1,11]].tolist(),int(role),sample,cue['events']]
    (tmp/'cues.json').write_text(json.dumps(plan,allow_nan=False))
    try:
        raw=subprocess.check_output([nex.resolve(),mode,HERE/'cues.nex'],cwd=tmp,env=ENV,
                                    timeout=30,stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        raise ValueError('invalid cue score, check order, cuts and open eyes') from exc
    lines=[vector(line,4) for line in raw.splitlines()]
    require(len(lines)==len(cue['events']) and all(int(x)==x for line in lines for x in line),
            'unexpected cue schedule')
    return dict(cue,score=[list(map(int,line)) for line in lines])


def setup(*args,**kwargs):
    return project(*args,**kwargs)[:4]


def project(nex,tmp,rows,rig,role,cue,mode='run',style=None):
    import numpy as np
    from chart import HERE,require
    from continuity import ENV,vector
    from night import lamps
    eyes=np.asarray(rig['eyes'],float)
    delta=eyes[1,:2]-eyes[0,:2]
    require(np.isfinite(eyes).all() and np.linalg.norm(delta)>1,'invalid eye baseline')
    roll=float(np.arctan2(delta[1],delta[0]))
    residual=(eyes[:,4]-roll).tolist()
    neutral=rows.copy()
    neutral[:,[1,34,35]]=0
    lighting=lamps(nex,tmp,neutral,mode).reshape(len(rows),10)
    path=np.column_stack([rows[:,[0,1,34,35,11]],rows[:,44:50],lighting])
    scored='score' in cue
    require('events' not in cue or scored,'unresolved cue schedule')
    if 'points' in cue:
        require(scored,'missing point schedule')
        path=np.column_stack([path,rows[:,36:38]])
    task=[path.tolist(),roll,residual,cue.get('start',-1),cue.get('stop',-1),int(role)]
    if cue.get('near') or scored:
        require(style is not None and len(style['eyes'])==2,'missing iris calibration')
        task.append([1.14*float(e[2])/float(p[2]) for e,p in zip(eyes,style['eyes'])])
    if scored:
        task.append([cue['reflection'],cue['score']])
        if 'points' in cue:
            task.append(cue['points'])
    (tmp/'fixation.json').write_text(json.dumps(task,allow_nan=False))
    out=subprocess.check_output([nex.resolve(),mode,HERE/'fixation.nex'],cwd=tmp,env=ENV,timeout=45)
    count=18 if scored else 17
    values=np.stack([vector(line,count) for line in out.splitlines()])
    require(values.shape==(len(rows),count) and np.isfinite(values).all(),'invalid fixation output')
    gaze=rows.copy()
    gaze[:,44:50]=values[:,:6]
    exposure=values[:,17]/100 if scored else np.full(len(rows),cue['reflection']/100)
    require(((exposure>=0)&(exposure<=1)).all(),'invalid reflected energy')
    return gaze,values[:,6:16].reshape(len(rows),2,5),residual,values[:,16],exposure


def accommodate(nex,tmp,rows,aimed,angles,weight,cue,mode='run'):
    """Apply the night response to the shared command in head coordinates."""
    import numpy as np
    from chart import HERE,require
    from continuity import ENV,vector
    include=np.zeros(len(rows),bool)
    for mark,(start,stop,_,_) in zip(cue['points'],cue['score'],strict=True):
        if mark:
            include[start:stop+1]=True
    gaze=aimed[:,44:50].reshape(-1,2,3).copy()
    c,s=np.cos(angles),np.sin(angles)
    u,v=gaze[:,:,0].copy(),gaze[:,:,1].copy()
    gaze[:,:,0]=c*u-s*v
    gaze[:,:,1]=c*v+s*u
    task=np.column_stack((rows[:,19],weight*include,rows[:,44:50],gaze.reshape(-1,6)))
    (tmp/'accommodation.json').write_text(json.dumps(task.tolist(),allow_nan=False))
    raw=subprocess.check_output([nex.resolve(),mode,HERE/'accommodation.nex'],cwd=tmp,env=ENV,timeout=45)
    radii=np.array([vector(line,1)[0] for line in raw.splitlines()])
    require(radii.shape==(len(rows),) and np.isfinite(radii).all() and
            np.array_equal(radii[~include],rows[~include,19]),'invalid near response')
    return radii
