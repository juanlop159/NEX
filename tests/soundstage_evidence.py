"""Replay the published soundstage study offline. No model or Vision required."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/soundstage'))
from direction import STAGE, NEURAL, packed, program, compile_job
from film import picture_id, sources
from render import digest
from nocturne_review import frame, rgb, match, texture, regions, observations, facial

STUDY = STAGE/'study'


def read(path):
    return json.loads(path.read_text())


def inventory():
    found = set()
    for line in (STUDY/'SHA256SUMS').read_text().splitlines():
        key, name = line.split('  ', 1)
        file = STUDY/name
        assert not file.is_symlink() and file.resolve().is_relative_to(STUDY)
        assert name not in found and file.is_file() and key == digest(file), name
        found.add(name)
    assert found == {str(f.relative_to(STUDY)) for f in STUDY.rglob('*')
                     if f.is_file() and f.name not in ('SHA256SUMS', '.DS_Store')}
    print('PASS archive', len(found), 'files')


def replay(nex, group):
    folder = STUDY/group
    r = read(folder/'result.json')
    job = read(folder/'job.json')
    assert r['job_sha256'] == digest(folder/'job.json')
    assert r['source'] == sources() and picture_id(job, r['source']) == r['picture_id']
    assert r['version'] == 'nex-soundstage/1' and r['plan']['render']
    rows, signals, cue = compile_job(nex, job)
    assert cue['frames'] + 1 == len(rows) == len(signals)
    assert r['plan']['poster'] == cue['accent']
    if group == 'photo':
        assert r['sound'] is None and r['plan']['decode_frames'] == 1
        return r
    n = 160 if group == 'jazz' else 280
    assert [i['tick'] for i in r['images']] == list(range(n))
    assert r['plan']['audio_samples'] == 2400*n and r['plan']['frames'] == n
    assert r['sound']['accent_sample'] == 2400*cue['accent']
    assert abs(r['sound']['lufs'] + 17.5) < .01
    published = read(folder/'cue.json')
    for key in ('pan', 'power'):
        np.testing.assert_allclose(cue.pop(key), published.pop(key), atol=1e-6, rtol=0)
    assert cue == published
    for file in folder.glob('frame_*.png'):
        assert r['images'][int(file.stem[6:])]['sha256'] == digest(file)
    if group in ('film', 'jazz'):
        for part in ('actor','scene','pose'):
            assert r['assets'][part] == digest(folder/part/(part+'.json'))
        assert read(folder/'scene/scene.json')['spec'] == job['picture']['scene']
        assert digest(folder/'poster.png') == r['images'][cue['accent']]['sha256']
        cut = 42 if group == 'film' else 0
        assert all(i['min_step'] is None for i in r['images'][:cut])
        assert min(i['min_step'] for i in r['images'][cut:]) > .12
    if group != 'linux/film':
        assert digest(folder/'film.mp4') == r['exports']['film.mp4']
    return r


def controls():
    for k in (40,120):
        def drift(d):
            delta = abs(frame(STUDY/d,k)-frame(STUDY/d,0))
            return delta[142:263,77:100].mean(), delta[142:263,:48].mean()
        before, after = drift('original'), drift('pinned')
        assert after[0] < before[0] and after[1] == 0
        print('PASS border', k, float(before[0]), float(after[0]))
    a,b = (regions(frame(STUDY/d,0)) for d in ('baseline','fill'))
    assert b['hair'] > a['hair'] and b['black_fraction'] < a['black_fraction']
    assert b['clipped_fraction'] == a['clipped_fraction']
    ref = NEURAL/'nocturne-study/passage'
    template = texture(frame(ref,0), observations(ref)[0])
    def compare(folder, ticks):
        faces = observations(folder)
        def score(k):
            im = rgb(folder/'poster.png') if k == 91 and folder == STUDY/'film' else frame(folder,k)
            return match(template,texture(im,faces[k]))
        values = [score(k) for k in ticks]
        print(folder.name, 'cheek correlations', [round(s,3) for s in values])
        return values
    for d, n, start in [('film',280,42),('jazz',160,0)]:
        obs = observations(STUDY/d)
        assert set(obs) == set(range(n))
        assert all(bool(obs[k]) == (k >= start) for k in range(n))
        print(d, 'nose offsets', [round(facial(obs[k])['offset_px'],2)
                                 for k in (start,91,n-1)])
    other = compare(NEURAL/'nocturne-study/cedar', (0,40,91,120,179,210))
    same = compare(STUDY/'film', (42,91,161,210)) + compare(STUDY/'jazz', (0,40,91,120))
    assert min(same) > max(other)


def audio(r):
    def stem(name):
        p = STUDY/'film'/(name+'.wav')
        assert digest(p) == r['sound']['stems'][name]
        with wave.open(str(p),'rb') as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes()) == (2,2,48000,672000)
            return np.frombuffer(w.readframes(672000),'<i2').reshape(-1,2)
    onset = int(np.flatnonzero(stem('accent').any(1))[0])
    assert 0 <= onset - r['sound']['accent_sample'] <= 4
    power = (stem('air').astype(float).reshape(280,2400,2)**2).mean(1)
    balance = (power[:,1]-power[:,0])/(power.sum(1)+.001)
    pan = read(STUDY/'film/cue.json')['pan']
    tracking = np.corrcoef(pan,balance)[0,1]
    master = stem('resonance')
    assert tracking > .95 and not master[[0,-1]].any()
    assert np.abs(master.astype(float)).max() < 32767
    print('PASS stereo pan', round(tracking,5),'first accent',onset)
    return master


def media(group, n, master=None):
    movie = STUDY/group/'film.mp4'
    def output(*args):
        return subprocess.check_output(args, timeout=90)
    data = output('ffprobe','-v','error','-count_frames','-show_streams','-of','json',movie)
    v,a = json.loads(data)['streams']
    assert (v['codec_name'],v['width'],v['height'],v['avg_frame_rate'],int(v['nb_read_frames'])) == ('h264',512,512,'20/1',n)
    assert (a['codec_name'],a['channels'],a['sample_rate']) == ('aac',2,'48000')
    assert float(v['duration']) == float(a['duration']) == n/20
    def stream(track,codec,fmt):
        return output('ffmpeg','-v','error','-xerror','-i',movie,'-map',track,'-c',codec,'-f',fmt,'-')
    video = stream('0:v','copy','h264')
    decoded = stream('0:a','pcm_s16le','s16le')
    pcm = np.frombuffer(decoded,'<i2').reshape(-1,2)
    assert n*2400 <= len(pcm) < n*2400+1024
    if master is not None:
        assert np.corrcoef(master.ravel(),pcm[:len(master)].ravel())[0,1] > .98
    print('PASS H.264 and AAC',group,n,'frames',len(pcm)-2400*n,'padding samples')
    return hashlib.sha256(video).digest(),hashlib.sha256(decoded).digest()


def benchmark():
    for name in ('first','unrolled','final'):
        folder = STUDY/'bench'/name
        for kind,item in read(folder/'timing.json').items():
            samples = [t for row in item['runs_ms'] for t in row[1:]]
            assert len(samples) == item['count'] and min(samples) > 0
            assert statistics.median(samples) == item['median_ms']
            if name == 'final':
                assert len(samples) == (18 if kind == 'serial' else 60)
    assert digest(STAGE/'mix.nex') in (folder/'bench.log').read_text()


def main(nex, probe):
    inventory()
    benchmark()
    for line in read(STUDY/'tokens.json')['examples']:
        assert line['brief'] < line['compact_fields'] < line['full']
    assert packed(program(nex,'Sol tren piano lluvia')) == packed(read(STUDY/'film/job.json'))
    assert packed(program(nex,'Sol train pluck rain')) == packed(read(STUDY/'remix/job.json'))
    f,j,m,l,p = [replay(nex,g) for g in ('film','jazz','remix','linux/film','photo')]
    assert f['assets']['opening'] == digest(STUDY/'film/platform/actor.json')
    assert p['images'] == [f['images'][91]] and p['picture_id'] == f['picture_id']
    assert j['plan']['unet_steps'] == 58 and j['picture_id'] != f['picture_id']
    for r in (m,l):
        assert r['reused'] == digest(STUDY/'film/result.json')
        assert r['images'] == f['images'] and r['assets'] == f['assets']
        assert r['picture_id'] == f['picture_id']
        assert r['plan']['decode_frames'] == r['plan']['unet_steps'] == 0
    assert l['nex'] != f['nex'] and l['sound']['stems'] == f['sound']['stems']
    assert l['exports']['film.avi'] == f['exports']['film.avi']
    for key in ('music','air','resonance'):
        assert (m['sound']['stems'][key] == f['sound']['stems'][key]) == (key == 'air')
    controls()
    master = audio(f)
    if probe:
        v,a = media('film',280,master)
        w,b = media('remix',280)
        assert v == w and a != b
        media('jazz',160)
    print('PASS cue replay, portrait controls, still, remix and Linux receipts')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    parser = argparse.ArgumentParser()
    parser.add_argument('nex',type=Path)
    parser.add_argument('--probe',action='store_true')
    args = parser.parse_args()
    main(args.nex.resolve(),args.probe)
