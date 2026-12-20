"""Opt-in directing cues, anchored to the actor and the original timeline."""
import json
import re
import subprocess


def options(parser,group):
    group.add_argument('--mirada',metavar='escena|camara@START-END|cerca@START-END',
                       help='align the camera and lamps, optionally look into camera during a shot')
    parser.add_argument('--reflejo',type=int,metavar='0..100',
                        help='percent of reflected lamp radiance for --mirada, default 100')


def parse(parser,a):
    if a.mirada is None:
        if a.reflejo is not None:
            parser.error('--reflejo requires --mirada')
        return
    match=re.fullmatch(r'(?:camara|cerca)@([0-9]{1,3})-([0-9]{1,3})',a.mirada)
    if not match and a.mirada!='escena':
        parser.error('use escena or camara@START-END')
    start,stop=map(int,match.groups()) if match else (-1,-1)
    if match and not (0<=start and start+8<=stop<=279):
        parser.error('camera interval needs at least nine frames within 0..279')
    power=a.reflejo if a.reflejo is not None else 100
    if not 0<=power<=100:
        parser.error('reflection percentage must be 0..100')
    near=a.mirada.startswith('cerca@')
    a.mirada=dict(start=start,stop=stop,reflection=power)
    if near:
        a.mirada["near"]=True
    a.wet=True


def setup(nex,tmp,rows,rig,role,cue,mode='run',style=None):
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
    task=[path.tolist(),roll,residual,cue['start'],cue['stop'],int(role)]
    if cue.get('near'):
        require(style is not None and len(style['eyes'])==2,'missing iris calibration')
        task.append([1.14*float(e[2])/float(p[2]) for e,p in zip(eyes,style['eyes'])])
    (tmp/'fixation.json').write_text(json.dumps(task,allow_nan=False))
    out=subprocess.check_output([nex.resolve(),mode,HERE/'fixation.nex'],cwd=tmp,env=ENV,timeout=45)
    values=np.stack([vector(line,17) for line in out.splitlines()])
    require(values.shape==(len(rows),17) and np.isfinite(values).all(),'invalid fixation output')
    gaze=rows.copy()
    gaze[:,44:50]=values[:,:6]
    return gaze,values[:,6:16].reshape(len(rows),2,5),residual,values[:,16]
