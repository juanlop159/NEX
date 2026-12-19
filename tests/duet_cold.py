"""Check the actual pre-pause state, sampled stages, frame contents and exported streams."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import wave

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/duet'))
import scene as s
from plate import m, digest, content, require
from smile import load


def probe(path):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_streams',
                                            '-of','json',path]))['streams']
    require(len(info)==2,'stream count')
    v,a=info
    require(v['codec_name']=='h264' and int(v['nb_read_frames'])==160 and
            (v['width'],v['height'],v['avg_frame_rate'])==(704,396,'20/1') and
            float(v['duration'])==8,'video timing')
    require(a['codec_name']=='aac' and a['channels']==2 and a['sample_rate']=='48000'
            and abs(float(a['duration'])-8)<.024,'audio timing')


def verify_sample(sample,film):
    # The first render owns the cold sampling. Both film segments are
    # read-only replays. Compare frames on both sides of the boundary.
    recorded=m.manifest(sample/'result.json')
    ticks=[0,38,39,159]
    expected=dict(film['identity'],preview=ticks,mp4=False)
    require(recorded['identity']==expected,'different sample inputs')
    require(len(recorded['runs'])==1 and len(recorded['frames'])==4,'sample length')
    run=recorded['runs'][0]
    require(run['first']==0 and run['count']==4 and not run['copied'] and run['unet']>0,
            'not a fresh sample')
    require(all(r['unet']==0 and not r['copied'] for r in film['runs']),'sampled during replay')
    for k,frame in zip(ticks,recorded['frames']):
        path=sample/f'frame_{k:03d}.png'
        require(frame==film['frames'][k] and not path.is_symlink() and digest(path)==frame['sha256'],
                'sample differs from film')
    return run['unet']


def check(nex,pause,folder,plate,warm=False,sample=None):
    early=m.manifest(pause)
    film=m.manifest(folder/'result.json')
    ident=film['identity']
    job=s.parse(nex,'Nai Eli taxi')
    spec,_,cue=s.score(nex,job)
    require(ident==early['identity'] and ident['job']==job and ident['nex']==digest(nex) and
            ident['sources']==s.sources() and ident['mode']=='live' and ident['mp4'] and
            ident['preview'] is None,'incorrect take')
    require(len(early['frames'])==39 and film['frames'][:39]==early['frames'] and
            early['runs']==film['runs'][:1] and [(r['first'],r['count']) for r in film['runs']]==
            [(0,39),(39,121)] and film['runs'][1]['unet']==0,'resume mismatch')
    receipt=m.manifest(plate/'plate.json')
    require(content(receipt)==ident['inputs'] and receipt['nex']==digest(nex) and
            receipt['source']==s.plate.sources() and receipt['spec']==spec and
            not receipt['free'] and len(receipt['people'])==len(receipt['stages'])==2 and
            receipt['weights']==s.plate.WEIGHTS,'input changed')
    load(plate,'plate',receipt)
    require(len(film['frames'])==160,'incomplete')
    require(not (warm and sample is not None),'separate sample requires a cold run')
    if not warm:
        stages=receipt['stages']
        require(receipt['backend']==ident['backend']=='cpu' and all(len(group)>=2 for group in stages)
                and all(not r['cached'] for group in stages for r in group),'expected a cold CPU run')
        steps=sum(r['unet'] for group in stages for r in group)+spec['job']['steps']
        sampled=early['runs'][0]['unet'] if sample is None else verify_sample(sample,film)
        require(steps==receipt['unet']==sampled,'sampling accounting')
    for k,frame in enumerate(film['frames']):
        require(frame['tick']==k and frame['sha256']==digest(folder/f'frame_{k:03d}.png') and
                frame['minimum']>.12 and 0<=frame['residual']<.06,'bad frame')
    for file,value in film['exports'].items():
        require(digest(folder/file)==value,'changed movie')
    require(m.manifest(folder/'cue.json')==cue and film['audio']['accent_sample']==86400,'score')
    for stem,value in film['audio']['stems'].items():
        path=folder/(stem+'.wav')
        require(digest(path)==value,'changed audio')
        with wave.open(str(path),'rb') as w:
            require(w.getparams()[:4]==(2,2,48000,384000),'bad pcm')
    probe(folder/'film.mp4')
    print('PASS',('warm' if warm else 'cold CPU'),'39 + 121 frames, audio, MP4, asset hashes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('nex',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('plate',type=Path)
    p.add_argument('--sample',type=Path,help='cold four-frame pass preceding the replay')
    a=p.parse_args()
    check(a.nex,a.root/'pause.json',a.root/'film',a.plate,sample=a.sample)
