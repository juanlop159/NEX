"""Audit a Vigía delivery against its original NEX build, without loading weights.

Replay checks the score, PCM and projected surfaces. Flow and decoder fingerprints
can be checked for consistency only. Pixel changes do not establish identity,
anatomical motion or complete eyelid closure.
"""
import argparse
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parents[1]/'tools/neural'
COUNT, RATE, FPS = 80, 48000, 20
SAMPLES = COUNT*RATE//FPS
SOURCES = ('vigia_clock.nex','vigia_jaw.nex','vigia_motion.py','vigia_replay.py','vigia_film.py',
           'head.nex','head_turn.py','attention.py','portrait_take.py','articulation.py',
           'orilla_neck.py','../../lib/score_render.nex')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    assert path.is_file() and not path.is_symlink(), path
    return path.read_bytes()


def unique(pairs):
    assert len(dict(pairs)) == len(pairs), 'duplicate JSON keys'
    return dict(pairs)


def finite(x):
    return type(x) in (int,float) and math.isfinite(x)


def header(take, exe):
    assert take['version'] == 'nex-vigia/1' and take['preview'] is False
    assert all(type(take[k]) is int for k in ('fps','count','unet','yaw','cue'))
    assert (take['fps'],take['count']) == (FPS,COUNT) and take['unet'] in (0,54,70)
    assert 1 <= abs(take['yaw']) <= 12 and 2 <= take['cue'] <= 18
    assert type(take['control']) is bool and take['backend'] in ('metal','cpu','cuda')
    assert re.fullmatch('[a-f0-9]{64}',take['bank']) and finite(take['lufs'])
    x,y,d = take['eye']
    assert all(map(finite, (x,y,d))) and 0 <= x < 512 and 0 <= y < 512 and 24 <= d <= 192
    assert take['nex'] == sha(read(exe)), 'NEX executable mismatch'
    sources = SOURCES
    if 'detail' in take:
        assert take['detail'] is True
        sources += ('faceta_detail.py','faceta.nex','faceta_plate.nex')
        assert all(type(row['support']) is int and 0 <= row['support'] <= 512**2
                   for row in take['records'])
        assert max(row['support'] for row in take['records'])>0
    if 'penumbra' in take:
        assert take['detail'] is True and len(take['penumbra']) == 2
        for origin, depth, lift, q in take['penumbra']:
            assert all(map(finite,(origin,depth,lift,q)))
            assert 0<=origin<=2.625 and 0<=depth<=255 and 0<=q<=1
            assert lift==q*min(1.4,max(0,origin-.98))
        sources += ('penumbra.py','penumbra_fold.nex')
    assert take['sources'] == {s:sha(read(HERE/s)) for s in sources}, 'source mismatch'


def check_bank(bank, take, folder):
    raw = read(bank/'bank.json')
    assert sha(raw) == take['bank'], 'bank receipt mismatch'
    meta = json.loads(raw, object_pairs_hook=unique)
    if meta['version']=='nex-vigia-bank/1':
        assert 'camera' not in meta and meta['sources']['vigia_bank.py']=='5b4aa2f2a79523b957c3e1d38f64adfccd9109931aef59e036fc99efacc59c8f'
    else:
        assert meta['version']=='nex-vigia-bank/2'
        for name in ('vigia_bank.py','penumbra_zoom.py','penumbra_zoom.nex','penumbra_camera.nex'):
            assert meta['sources'][name]==sha(read(HERE/name))
        camera=meta['camera']
        lens=camera['zoom']
        if lens is None:
            assert camera['original']==meta['prefix']
        else:
            assert camera['close'] is True and lens['source']==camera['original']
            assert lens['result']==meta['prefix']!=camera['original']
            assert meta['files']['wide.png']==sha(read(bank/'wide.png'))
    assert all(meta[k] == take[k] for k in ('nex','backend','eye'))
    assert type(meta['reused']) is bool and meta['unet'] == (54 if meta['reused'] else 70)
    assert take['unet'] == (meta['unet'] if folder.resolve() == bank.resolve() else 0)
    assert meta['files']['scene.png'] == sha(read(bank/'scene.png'))
    with Image.open(bank/'scene.png') as scene, Image.open(folder/'frame_000.png') as first:
        assert np.array_equal(scene, first), 'opening frame differs from the bank'


def surface(raw, yaw):
    grid = np.asarray(raw.translate(None,b'[]').split(), dtype='f').reshape(128,128,7)
    assert np.isfinite(grid).all()
    flags = np.zeros((128,128), int)
    for k in (0,1):
        x,y = grid[:,:,2*k],grid[:,:,2*k+1]
        visible = (x>=0) & (x<512) & (y>=0) & (y<512) & (grid[:,:,4+k]>0)
        flags += visible*(1<<k)
    counts = np.bincount(flags[grid[:,:,6]>0], minlength=4).tolist()
    assert sum(counts) > 0
    return dict(map_sha256=sha(raw), yaw=yaw, visibility=counts)


def replay(exe, take):
    with tempfile.TemporaryDirectory(prefix='vigia-audit-') as tmp:
        def run(source, *args):
            return subprocess.check_output([exe.resolve(),'run',HERE/source,*map(str,args)],
                cwd=tmp, env=dict(os.environ, NEX_NO_UPDATE='1'), timeout=120)

        line, loudness = run('vigia_clock.nex', take['yaw'], take['cue'], 1).splitlines()
        assert line.startswith(b'[') and line.endswith(b']')
        events = np.asarray(line[1:-1].split(),dtype=float).reshape(COUNT,5)
        assert np.isfinite(events).all() and events[take['cue']+6,2] == 1
        assert np.max(abs(events[[0,-1]])) < 1e-11
        assert float(loudness) == take['lufs'] and sha(read(Path(tmp)/'mix.wav')) == take['wav'], 'score mismatch'
        eye, maps = take['eye'], {}
        # Equal angles reuse the identical input to head.nex, including constant holds.
        for yaw in events[:,0].tolist():
            if yaw not in maps:
                raw = run('head.nex',512,512,1.0,*eye,0,*eye,yaw)
                maps[yaw] = surface(raw,yaw)
        return events, maps


def timeline(rows, events, maps):
    assert len(rows) == COUNT
    flows, images = {}, {}
    for i, (row,event) in enumerate(zip(rows,events.tolist(),strict=True)):
        assert type(row['tick']) is type(row['sample']) is int
        assert (row['tick'],row['sample']) == (i,i*RATE//FPS), ('tick/sample',i)
        assert all(map(finite,row['event'])) and row['event'] == event, ('event',i)
        yaw = event[0]
        proof = row['projection']
        assert finite(proof['yaw']) and all(type(n) is int for n in proof['visibility'])
        assert proof == maps[yaw], ('projection',i)
        counts = proof['visibility']
        assert type(row['hidden']) is int and row['hidden'] == counts[0]+counts[2], ('occlusion',i)
        low = min(6,6*math.floor(yaw/6))
        assert row['keys'] == [low,low+6] and row['weight'] == (yaw-low)/6, ('pose blend',i)
        assert all(re.fullmatch('[a-f0-9]{64}',row[k]) for k in ('flow','features','png'))
        assert flows.setdefault(yaw,row['flow']) == row['flow'], ('inconsistent flow',i)
        assert images.setdefault(row['features'],row['png']) == row['png'], ('inconsistent decode',i)
    assert len(set(flows.values())) > 1 and len(images) >= 3, 'frozen trace'


# Same packet, decode and per-channel error limits as neural_orilla_turn.py.
def clock(data):
    v, a = data['streams']
    assert (v['codec_name'],v['pix_fmt'],v['width'],v['height']) == ('h264','yuv420p',512,512)
    tick = Fraction(v['time_base'])
    assert int(v['nb_frames']) == COUNT and Fraction(v['avg_frame_rate']) == FPS
    assert v['start_pts'] == 0 and v['duration_ts']*tick*FPS == COUNT
    assert (a['codec_name'],a['channels'],int(a['sample_rate'])) == ('aac',2,RATE)
    assert Fraction(a['time_base']) == Fraction(1,RATE) and a['start_pts'] == 0
    assert a['duration_ts'] == SAMPLES
    video = sorted((p for p in data['packets'] if p['stream_index']==0), key=lambda p:p['pts'])
    audio = [p for p in data['packets'] if p['stream_index']==1]
    assert len(video) == COUNT and len(audio) == int(a['nb_frames'])
    assert all(p['pts']*tick*FPS == k and p['duration']*tick*FPS == 1 for k,p in enumerate(video))
    sample = audio[0]['pts']
    assert -1024 <= sample <= 0
    for packet in audio:
        assert packet['pts'] == packet['dts'] == sample and 0 < packet['duration'] <= 1024
        sample += packet['duration']
    assert sample == SAMPLES


def compare_audio(path, raw):
    with wave.open(str(path),'rb') as f:
        assert f.getparams()[:4] == (2,2,RATE,SAMPLES)
        pcm = f.readframes(SAMPLES)
    assert len(pcm) == SAMPLES*4 and len(raw)%4 == 0
    # Decoded AAC can include a final partial packet of padding.
    assert SAMPLES <= len(raw)//4 < SAMPLES+1024
    x, y = [np.frombuffer(b, '<i2').astype(float).reshape(-1,2) for b in (pcm, raw[:len(pcm)])]
    rms = np.sqrt(np.mean(x*x,axis=0))
    residual = np.sqrt(np.mean((x-y)**2,axis=0))
    assert np.all((rms>0) & (residual<.1*rms)), 'muted or mismatched channel'
    assert not np.array_equal(x[:,0], x[:,1]) and not np.array_equal(y[:,0], y[:,1])
    return dict(samples=SAMPLES, decoded_padding=len(raw)//4-SAMPLES, rms=rms.tolist(),
                relative_error=(residual/rms).tolist())


def movement(frames, eye, blink, turn):
    """Measure RGB8 change relative to rest in two eye windows and the central face."""
    x,y,d = eye

    def delta(tick, cx, cy, rx, ry):
        left, right = max(0,round(cx-rx*d)), min(512,round(cx+rx*d))
        top, bottom = max(0,round(cy-ry*d)), min(512,round(cy+ry*d))
        assert left < right and top < bottom, 'region outside frame'
        patch = np.s_[top:bottom,left:right]
        return float(np.abs(frames[tick][patch].astype(np.int16)-frames[0][patch]).mean())

    eyes = [delta(blink,x+side*d,y,.27,.2) for side in (-.5,.5)]
    face = delta(turn,x,y+.65*d,.45,.35)
    # A blink must stand out above the export MAE allowance. Require visible
    # central change even for the smallest one-degree command.
    assert min(eyes) > 5, ('missing eye change',eyes)
    assert face > 2, ('missing face change',face)
    return dict(eye_mae=eyes,face_mae=face)


def compare_frames(folder, take, events, raw):
    decoded = np.frombuffer(raw,'u1').reshape(COUNT,512,512,3)
    times = int(np.argmax(events[:,2])), int(np.argmax(abs(events[:,0])))
    errors, pixels, anchors = [], [], {}
    names = [folder/f'frame_{i:03}.png' for i in range(COUNT)]
    assert set(folder.glob('frame_*.png')) == set(names)
    for i,(path,row,frame) in enumerate(zip(names,take['records'],decoded,strict=True)):
        assert sha(read(path)) == row['png'], path.name
        with Image.open(path, formats=['PNG']) as image:
            assert image.mode == 'RGB' and image.size == (512,512) and image.n_frames == 1
            rgb = np.asarray(image)
            pixels.append(sha(rgb))
            if i in (0,*times):
                anchors[i] = rgb
            mae = float(np.abs(rgb.astype(np.int16)-frame).mean())
            assert mae < 5, (path.name,mae)
            errors.append(mae)
    assert pixels[0] == pixels[-1], 'did not return to opening RGB'
    eye = take['eye']
    result = dict(photos=len(pixels),mean_mae=float(np.mean(errors)),max_mae=max(errors),
                  distinct_rgb=len(set(pixels)),distinct_decoded=len({sha(p) for p in decoded}),
                  blink_tick=times[0],turn_tick=times[1],png=movement(anchors,eye,*times),
                  decoded=movement(decoded,eye,*times))
    for tick in times:
        reject(movement, {**anchors,tick:anchors[0]},eye,*times)
    return result


def reject(fn, *args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('mutation accepted')


def negatives(rows, events, maps, meta, audio):
    # Mutate fresh copies of accepted objects. Video freeze tests run in compare_frames.
    tick = int(np.argmax(events[:,2]))
    count = 2
    for key in ('sample','event','projection','features','png'):
        bad = copy.deepcopy(rows)
        if key == 'png':
            bad[-1][key] = bad[tick][key][1:]
        else:
            bad[tick][key] = bad[0][key]
        reject(timeline,bad,events,maps)
        count += 1
    for channel in (0,1):
        altered = copy.deepcopy(meta)
        next(p for p in altered['packets'] if p['stream_index']==channel)['pts'] += 1
        reject(clock,altered)
        count += 1
    reject(compare_audio,audio,bytes(SAMPLES*4))
    return count + 1


def audit(folder, exe, bank=None):
    assert folder.is_dir() and not folder.is_symlink()
    take = json.loads(read(folder/'take.json'), object_pairs_hook=unique)
    header(take,exe)
    movie, audio = folder/'film.mp4', folder/'mix.wav'
    assert sha(read(movie)) == take['movie'] and sha(read(audio)) == take['wav']
    if bank is None and take['unet']:
        bank = folder
    if bank is not None:
        check_bank(bank,take,folder)
    events, maps = replay(exe,take)
    timeline(take['records'],events,maps)
    source = ['-protocol_whitelist','file','-f','mov','-threads','1','-i',movie.resolve()]
    meta = json.loads(subprocess.check_output(['ffprobe','-v','error',*source,
        '-show_streams','-show_packets','-of','json'], timeout=60))
    clock(meta)
    def decode(*opts):
        return subprocess.check_output(['ffmpeg','-v','error','-nostdin','-xerror','-filter_threads','1',
            *source, *opts, '-threads','1','-'],timeout=90)
    frames = compare_frames(folder,take,events,decode('-map','0:v:0','-fps_mode','passthrough',
                                                      '-pix_fmt','rgb24','-f','rawvideo'))
    sound = compare_audio(audio, decode('-map','0:a:0','-f','s16le'))
    count = negatives(take['records'],events,maps,meta,audio)
    return dict(fps=FPS,duration_s=COUNT/FPS,video=frames,audio=sound,negative_controls=count,
                maps_checked=COUNT,maps_replayed=len(maps),cue=take['cue'],cue_sample=take['cue']*RATE//FPS,
                requested_yaw=take['yaw'],control=take['control'],reported_unet=take['unet'],
                bank_checked=bank is not None,movie=take['movie'],wav=take['wav'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--nex',type=Path,required=True,help='trusted original NEX executable')
    parser.add_argument('--bank',type=Path,help='check an external bank receipt and opening frame')
    args = parser.parse_args()
    print(json.dumps(audit(args.folder,args.nex,args.bank),allow_nan=False,sort_keys=True))
