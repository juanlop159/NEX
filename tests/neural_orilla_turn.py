"""Audit recorded turn timing, solver traces and delivery. No inference or identity score."""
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
import wave

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parents[1]/'tools/neural'
COUNT, RATE, FPS = 24, 48000, 16
SAMPLES = COUNT*RATE//FPS
SOURCES = ('orilla_clock.nex', 'orilla_film.py', 'head.nex', 'head_turn.py', 'articulation.py','portrait_take.py','orilla_neck.py')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    assert path.is_file() and not path.is_symlink(), path.name
    return path.read_bytes()


def unique(pairs):
    assert len(dict(pairs)) == len(pairs), 'duplicate JSON keys'
    return dict(pairs)


def distinct(values):
    assert all(type(v) is str and re.fullmatch('[a-f0-9]{64}', v) for v in values)
    assert len(set(values)) == len(values), 'duplicate signature'


def timeline(job, turn):
    assert job['version'] == 'nex-orilla/1' and turn['version'] == 'nex-orilla-turn/1'
    assert (turn['fps'], turn['rate'], turn['samples'], turn['unet']) == (FPS, RATE, SAMPLES, 92)
    assert math.isfinite(turn['lufs'])
    assert type(job['reused']) is bool
    assert set(job['results']) in ({'scene'}, {'scene','geometry'})
    assert job['unet'] == 112 + 16*(not job['reused']) + 24*('geometry' in job['results'])
    scene = job['results']['scene']['trace']
    assert len(scene) == 20
    for i, step in enumerate(scene):
        assert step['step'] == i+1 and step['context'] == (2 if i < 16 else 1)
        assert (step['state'] != step['raw']) == (i < 16)
    distinct(turn['signature'])
    assert len(turn['signature']) == 2 and turn['signature'][0] == scene[15]['state']
    angle = turn['head']['finish'][-1]
    assert type(angle) is int and 1 <= abs(angle) <= 14
    assert turn['head'] == dict(start=[*job['eye'], 0], finish=[*job['eye'], angle])
    rows = turn['records']
    assert len(rows) == COUNT and rows[0]['png'] == job['images']['scene.png']
    hashes = [step['state'] for step in scene]
    for i, row in enumerate(rows):
        assert (row['tick'], row['sample']) == (i, i*RATE//FPS)
        u = Fraction(i, COUNT-1)
        expected = angle*(6*u**5 - 15*u**4 + 10*u**3)
        projection = row['projection']
        assert abs(projection['yaw'] - float(expected)) < 1e-11, 'wrong yaw clock'
        counts = projection['visibility']
        assert len(counts) == 4 and all(type(n) is int and n >= 0 for n in counts)
        assert 0 < sum(counts) <= 128**2
        assert len(row['refinements']) == (4 if i else 0)
        hashes.extend(row['refinements'])
    distinct(hashes)
    distinct([row['projection']['map_sha256'] for row in rows])
    distinct([row['features'] for row in rows])
    distinct([row['png'] for row in rows])


def check_maps(exe, job, turn):
    """Optional exact replay with a trusted NEX build. No neural model is loaded."""
    assert sha(read(exe)) == job['actor']['nex']
    env = dict(os.environ, NEX_NO_UPDATE='1')
    def run(source, *args):
        return subprocess.check_output([exe.resolve(), 'run', HERE/source, *map(str,args)],
                                       env=env, timeout=60)
    head = turn['head']
    clock = run('orilla_clock.nex', head['finish'][-1], 0).strip()
    fractions = list(map(float, clock[1:-1].split()))
    for fraction, row in zip(fractions, turn['records'], strict=True):
        raw = run('head.nex', 512, 512, fraction, *head['start'], *head['finish'])
        assert sha(raw) == row['projection']['map_sha256']
        grid = np.asarray(raw.translate(None, b'[]').split(), dtype='f').reshape(128,128,7)
        flags = np.zeros((128,128), int)
        for k in (0,1):
            x, y = grid[:,:,2*k], grid[:,:,2*k+1]
            visible = (x>=0) & (x<512) & (y>=0) & (y<512) & (grid[:,:,4+k]>0)
            flags += visible*(1<<k)
        assert np.bincount(flags[grid[:,:,6]>0], minlength=4).tolist() == row['projection']['visibility']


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


def compare_frames(folder, rows, raw):
    decoded = np.frombuffer(raw, 'u1').reshape(COUNT,512,512,3)
    errors, pixels = [], []
    names = [folder/f'pose_{i:02}.png' for i in range(COUNT)]
    assert set(folder.glob('pose_*.png')) == set(names)
    for path, row, frame in zip(names, rows, decoded, strict=True):
        assert sha(read(path)) == row['png']
        with Image.open(path, formats=['PNG']) as image:
            assert image.mode == 'RGB' and image.size == (512,512) and image.n_frames == 1
            pixels.append(sha(image.tobytes()))
            mae = float(np.abs(np.asarray(image, dtype=np.int16)-frame).mean())
            assert mae < 5, (path.name, mae)
            errors.append(mae)
    distinct(pixels)
    return dict(photos=len(pixels), mean_mae=float(np.mean(errors)), max_mae=max(errors),
                distinct_decoded=len({sha(p.tobytes()) for p in decoded}))


def reject(fn, *args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('mutation accepted')


def audit(folder, exe):
    job = json.loads(read(folder/'orilla.json'), object_pairs_hook=unique)
    result = read(folder/'turn.json')
    assert job['turn'] == dict(unet=92, file=sha(result))
    turn = json.loads(result, object_pairs_hook=unique)
    timeline(job, turn)
    actor = job['actor']
    assert actor['version'] == 'nex-orilla-state/1' and actor['job'] == job['specs'][0]
    driver = 'sd15_mlx.py' if actor['backend'] == 'metal' else 'sd15_torch.py'
    state = ('orilla_state.py', 'sample.nex', 'render.py', 'worker.py', 'depth_keys.py', driver)
    scene = ('orilla.nex', 'orilla_scene.py', 'dupla.py', 'dupla_light.nex', 'depth_take.py',
             '../casting/fit.nex', '../casting/fit.py', '../casting/contour.py','orilla_moon.nex','orilla_moon.py')
    for receipt, files in ((turn, SOURCES), (job, scene), (actor, state)):
        assert receipt['sources'] == {s:sha(read(HERE/s)) for s in files}
    assert job['fit'] == sha(read(folder/'fit.json'))
    names = ['component.png', 'estimate.png', 'scene.png']
    if 'geometry' in job['results']:
        names.extend(('day.png', 'geometry.png'))
    assert job['images'] == {s:sha(read(folder/s)) for s in names}
    if exe:
        check_maps(exe, job, turn)
    movie, audio = folder/'turn.mp4', folder/'mix.wav'
    assert sha(read(movie)) == turn['movie'] and sha(read(audio)) == turn['wav']
    source = ['-protocol_whitelist','file','-f','mov','-threads','1','-i',movie.resolve()]
    meta = json.loads(subprocess.check_output(['ffprobe','-v','error',*source,
        '-show_streams','-show_packets','-of','json'], timeout=60))
    clock(meta)
    def decode(*opts):
        return subprocess.check_output(['ffmpeg','-v','error','-nostdin','-xerror','-filter_threads','1',
            *source, *opts, '-threads','1','-'],timeout=90)
    frames = compare_frames(folder,turn['records'],decode('-map','0:v:0','-fps_mode','passthrough',
                                                          '-pix_fmt','rgb24','-f','rawvideo'))
    sound = compare_audio(audio, decode('-map','0:a:0','-f','s16le'))
    # Each negative starts from an intact, already checked object in memory.
    for key in ('sample','png','projection','refinements'):
        bad = copy.deepcopy(turn)
        bad['records'][7][key] = bad['records'][6][key]
        reject(timeline, job, bad)
    bad = copy.deepcopy(turn)
    bad['signature'][0] = job['results']['scene']['trace'][14]['state']
    reject(timeline, job, bad)
    for channel in (0,1):
        altered = copy.deepcopy(meta)
        next(p for p in altered['packets'] if p['stream_index']==channel)['pts'] += 1
        reject(clock, altered)
    reject(compare_audio, audio, bytes(SAMPLES*4))
    return dict(fps=FPS, duration_s=COUNT/FPS, video=frames, audio=sound, negative_controls=8,
                maps_replayed=COUNT if exe else 0, additional_refinements=turn['unet'],
                requested_yaw=turn['head']['finish'][-1], movie=turn['movie'])


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--nex', type=Path, help='recompute all geometry maps with the trusted original build')
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.nex), allow_nan=False, sort_keys=True))
