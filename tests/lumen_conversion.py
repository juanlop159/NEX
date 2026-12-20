"""Isolate Axis AAC decoding from planar float conversion. Keep axis_check as the gate."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np


TOOLS = Path(__file__).resolve().parents[1] / 'tools'
MODES = {'native': [], 'scalar': ['-cpuflags', '0']}
FRAMES = 672768


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ffmpeg(mode, args, fmt, raw=None):
    cmd = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-xerror', *MODES[mode],
           *args, '-vn', '-c:a', 'pcm_' + fmt, '-f', fmt, 'pipe:1']
    data = subprocess.check_output(cmd, input=raw, timeout=60)
    values = np.frombuffer(data, dtype='<f4' if fmt == 'f32le' else '<i2')
    if values.size != FRAMES * 2 or not np.isfinite(values).all():
        raise ValueError(f'invalid {mode} {fmt} stream')
    return values.reshape(FRAMES, 2)


def difference(a, b):
    # Widen before subtraction. Axis counts stereo pairs, not channels.
    delta = np.abs(a.astype(np.int32) - b)
    return dict(values=int(np.count_nonzero(delta)),
                pairs=int(np.count_nonzero(delta.any(axis=1))),
                peak=int(delta.max()))


def quantizers(source):
    f = source.astype(np.float64)
    nearest = np.rint(f * 32768).clip(-32768, 32767).astype('<i2')
    q31 = np.trunc(f * (2**31)).clip(-(2**31), 2**31 - 1).astype(np.int64)
    return {'nearest_even': nearest, 'q31_high_word': (q31 >> 16).astype('<i2')}


def measure(movie, expected, reference):
    checksum = digest(movie.read_bytes())
    if checksum != expected['source'] or expected['samples'] != FRAMES:
        raise ValueError(f'unverified input {movie}')
    direct = {m: ffmpeg(m, ['-i', movie], 's16le') for m in MODES}
    decoded = {m: ffmpeg(m, ['-i', movie], 'f32le') for m in MODES}
    results = {}
    for decoder, source in decoded.items():
        raw = source.tobytes()
        # AAC emits planar floats. Restore that layout before converting the
        # interleaved pipe data. Otherwise FFmpeg may dispatch a different kernel.
        args = ['-f', 'f32le', '-ar', '48000', '-ac', '2', '-i', 'pipe:0',
                '-af', 'aformat=sample_fmts=fltp']
        converted = {m: ffmpeg(m, args, 's16le', raw) for m in MODES}
        models = quantizers(source)
        results[decoder] = dict(
            f32le=digest(raw), direct_s16le=digest(direct[decoder]),
            direct_matches_m4=digest(direct[decoder]) == reference[decoder]['pcm'][movie.parent.name],
            replay_matches_direct=np.array_equal(converted[decoder], direct[decoder]),
            conversion_only=difference(converted['native'], converted['scalar']),
            conversions={m: dict(s16le=digest(pcm),
                                 vs_direct=difference(pcm, direct[decoder]),
                                 vs_models={k: difference(pcm, v) for k, v in models.items()})
                         for m, pcm in converted.items()})
    if digest(movie.read_bytes()) != checksum:
        raise ValueError(f'input changed during measurement {movie}')
    return dict(source=checksum, direct_difference=difference(direct['native'], direct['scalar']),
                f32_values_changed=int(np.count_nonzero(decoded['native'] != decoded['scalar'])),
                decoders=results)


def audit(root):
    inputs = json.loads((TOOLS / 'beacon/study/pcm.json').read_text())
    reference = json.loads((TOOLS / 'lumen/study/audio-m4.json').read_text())['decoders']
    movies = {name: measure(root / name / 'film.mp4', inputs[name], reference)
              for name in ('station', 'station-2', 'station-3')}
    ok = all(d['replay_matches_direct'] for item in movies.values() for d in item['decoders'].values())
    version = subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0]
    return dict(machine=platform.machine(), ffmpeg=version, rate=48000, stereo_pairs=FRAMES,
                movies=movies, replay_matches_direct=ok)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    report = audit(parser.parse_args().root)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report['replay_matches_direct']:
        raise SystemExit('FLTP replay differs from direct conversion')
