"""Re-encode verified open and reopening pictures, using the take clock."""
import json
import subprocess
from types import SimpleNamespace

from chart import HERE,digest,m,require
from continuity import ENV,vector
from finish import export,validate
from master import encode


def choose(exe,tmp,data,mode='run'):
    (tmp/'join.json').write_text(json.dumps(data,allow_nan=False))
    raw=subprocess.check_output([exe,mode,HERE/'join.nex'],cwd=tmp,env=ENV,timeout=30)
    route=vector(raw.strip(),280)
    require(len(route)==280 and all(i in (0,1) for i in route),'invalid frame selection')
    return list(map(int,route))


def combine(a,tmp,paths,docs,rows,links):
    from premiere import read
    study,sha=read(a.iris)
    cast=docs[2]
    require(len(paths)==4 and study['version']=='nex-ray-study/1' and study['unet']==0 and
            all(study[k]==v for k,v in links.items()) and study['nex']==digest(a.nex) and
            study['eyes']==cast['identity']['eyes'] and len(study['frames'])==280 and
            study['audio']['stems']==cast['audio']['stems'] and
            study['audio']['accent_sample']==cast['audio']['accent_sample'],'different Iris movie')
    pair=[study['frames'],docs[-1]['frames']]
    data=[]
    for k,frame in enumerate(cast['frames']):
        check=pair[0][k]
        require(all(check[key]==frame[key] for key in ('tick','role','yaw')),'Iris pose mismatch')
        data.append([k,float(rows[k,11]),*[int(seq[k]['sha256']!=frame['sha256']) for seq in pair]])
    order=choose(a.nex,tmp,data)
    optical={}
    if getattr(a,'foco',False):
        from focus_layer import merge,replay
        links['focus'],optical=replay(a,tmp,rows,links['control'])
    dest=tmp/'joined'
    dest.mkdir()
    frames=[]
    for k,index in enumerate(order):
        name=f'frame_{k:03}.png'
        for part,source in enumerate((a.iris,paths[-1])):
            item=pair[part][k]
            path=validate(source/name,item['sha256'])
            if part==index:
                if k in optical:
                    src=validate(paths[0]/name,docs[0]['frames'][k]['sha256'])
                    frames.append(merge(path,src,tmp/'focus'/name,dest/name,item,optical[k]))
                    continue
                m.seal(dest/name,path.read_bytes())
                validate(dest/name,item['sha256'])
                frames.append(item)
    # The two encoded movies are never concatenated. Start one new
    # video clock at zero and use the original four stem files once.
    media=export(SimpleNamespace(out=dest,nex=a.nex),paths[0],docs[0]['audio'])
    master,proof=encode(dest,dest,frames)
    validate(a.iris/'result.json',sha)
    links.update(iris=sha,lid_frames=[i for i,flag in enumerate(order) if flag])
    return dest,dict(frames=frames,master=dict(sha256=master,**proof),**media)
