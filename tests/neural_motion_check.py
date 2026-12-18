"""Offline contracts for temporal state, pose review and movie boundaries."""
import shutil
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from articulation import FeatureGuide
from motion import Memory, parse_motion, plan, encode_movie
from motion_review import evaluate, travel, compact
from render import digest


def refused(test,*args):
    try:
        test(*args)
    except ValueError:
        return
    raise AssertionError('accepted invalid sequence or state')


def memory_check():
    rng = np.random.default_rng(17)
    key = 'up_blocks.2.attentions.1.transformer_blocks.0.attn1.to_k'
    x,y,z = rng.normal(size=(3,2,32,4))
    for mode in ['spatial','moments']:
        memory=Memory(mode)
        memory.start(0,.72)
        assert memory.apply(key,x) is x
        refused(memory.apply,key,x)
        refused(memory.start,2,.72)
        refused(memory.start,1,.5)
        memory.start(1,.72)
        for skip in [key[:-1]+'q',key.replace('attn1','attn2'),key.replace('up_','down_')]:
            assert memory.apply(skip,y) is y
        refused(memory.apply,key[:-1]+'v',y)
        memory.apply(key,y)
        memory.start(2,.72)
        got=memory.apply(key,z)
        if mode=='spatial':
            want=.28*z+.72*(.65*x+.35*y)
        else:
            def mean(v):
                return np.sum(v,axis=1,keepdims=True)/32
            def std(v):
                return np.sqrt(mean((v-mean(v))**2)+1e-5)
            want=.28*z+.72*((z-mean(z))/std(z)*(.65*std(x)+.35*std(y))+.65*mean(x)+.35*mean(y))
        np.testing.assert_allclose(got,want,rtol=0,atol=1e-13)
        memory.start(0,0)
        assert memory.apply(key,z) is z and not memory.anchor
        # A constant feature map has zero variance and must stay finite.
        memory.start(0,.85)
        memory.apply(key,x)
        memory.start(1,.85)
        assert np.isfinite(memory.apply(key,np.ones_like(y))).all()


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    nex=Path(sys.argv[1]).resolve()
    memory_check()
    guide=FeatureGuide(.75,False)
    field = np.broadcast_to(np.arange(16,dtype='f')[None,:,None],(8,16,3)).copy()
    assert np.array_equal(guide.mix(field),field)
    flow = np.zeros((2,4,2),dtype='f')
    flow[:,:,0]=.25
    guide.maps.append((flow,np.ones((2,4,1),'f')))
    mixed=guide.mix(np.zeros_like(field))
    np.testing.assert_allclose(mixed,.75*np.minimum(field+1,15),atol=0,rtol=0)
    assert guide.index==1
    job=json.loads((HERE/'motions/turn.json').read_bytes())
    for bad in [dict(memory='unknown'),dict(end=job['prompt']),dict(share=True),
                dict(share=float('nan')),dict(share=.86),dict(fps=23),dict(seed=False),
                dict(steps=31),dict(frames=17),dict(frames=1),dict(reference='file.png'),
                dict(end=''),dict(steps=30,frames=16),dict(width=321)]:
        refused(parse_motion,dict(job,**bad))
    for p in (HERE/'motions').glob('*.json'):
        parse_motion(json.loads(p.read_bytes()))
    flags=set()
    assert travel([179,-179],flags)==2 and flags=={'insufficient-rotation'}
    flags.clear()
    assert travel([0,26],flags)==26 and flags=={'pose-jump'}
    flags.clear()
    assert travel([0,8,16],flags)==16 and not flags
    with tempfile.TemporaryDirectory() as d:
        track,sharing=plan(nex,job,Path(d))
        assert track[0]==0 and track[-1]==1 and max(sharing)==job['share']
    jointjob=json.loads((HERE/'motions/wrist.json').read_text())
    for bad in [{'pivot':[0,512]},{'pivot':[False,2]},{'degrees':0},{'degrees':26},
                {'features':1},{'features':True},{'reach':0},{'restart':5},{'restart':19},{'unknown':'x'}]:
        refused(parse_motion,dict(jointjob,joint={**jointjob['joint'],**bad}))
    refused(parse_motion,dict(jointjob,share=.1))
    refused(parse_motion,dict(jointjob,memory='moments'))
    for name,mode in (('wrist','wave'),('tilt','tilt'),('guided','tilt'),('palm','wave')):
        source=HERE/'motion-study'/name
        data=json.loads((source/'receipt.json').read_bytes())
        observations=[json.loads(row) for row in (source/'observations.jsonl').read_text().splitlines()]
        job=data['job']
        with tempfile.TemporaryDirectory() as d:
            dst=Path(d)
            for file in list(source.glob('frame_*.png'))+[source/'receipt.json']:
                shutil.copyfile(file,dst/file.name)
            encode_movie(nex,dst,job['fps'],job['frames'])
            assert digest(dst/'motion.avi')==data['movie_sha256']
            report=evaluate(dst,mode,lambda _:observations)
            saved=json.loads((source/'review.json').read_text())
            assert compact(report)==compact(saved)
            assert len(report['frames'])==job['frames']
            refused(evaluate,dst,mode,lambda _:observations[::-1])
            former=observations[1]
            observations[1]=dict(former,hands=[],faces=[])
            assert evaluate(dst,mode,lambda _:observations)['decision']=='reject'
            observations[1]=former
            data['job']['joint']['degrees'] *= -1
            (dst/'receipt.json').write_text(json.dumps(data))
            assert 'missed-joint-target' in evaluate(dst,mode,lambda _:observations)['flags']
            (dst/'frame_000.png').write_bytes(b'truncated')
            refused(evaluate,dst,mode,lambda _:observations)
    study = HERE/'motion-study'
    lean = json.loads((study/'unguided-receipt.json').read_bytes())
    guided = json.loads((study/'guided/receipt.json').read_bytes())
    assert len(lean['frames'])==len(guided['frames'])==8
    assert [row['latent'] for row in lean['frames']]==[row['latent'] for row in guided['frames']]
    assert lean['frames'][0]['sha256']==guided['frames'][0]['sha256']
    assert digest(study/'unguided.png')==lean['frames'][-1]['sha256']
    assert lean['frames'][-1]['sha256']!=guided['frames'][-1]['sha256']
    print('PASS archived frames, exact AVI replay, missing observation, wrong direction and corruption')
    print('PASS prompt budget, spatial and moment memory, CFG isolation, reset, rotation guards')


if __name__=='__main__':
    main()
