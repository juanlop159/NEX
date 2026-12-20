"""Keep Lumen's compressed H.264 picture and original stereo mix in print.mkv.

Input is the output directory of ./entrega. This print is separate from
the AAC preview and the optional full RGB master. No neural runtime needed.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

FFMPEG = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-n']
MP4, MIX, PRINT = 'film.mp4', 'resonance.wav', 'print.mkv'
FRAMES, FPS, RATE = 280, 20, 48000
SAMPLES = FRAMES * RATE // FPS


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    require(not path.is_symlink() and path.is_file(), f'invalid file {path.name}')
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sources(kit):
    for part in (kit.absolute(), *kit.absolute().parents):
        if sys.platform == 'darwin' and str(part) in ('/tmp', '/var'):
            continue
        require(not part.is_symlink(), 'linked kit')
    # ./entrega emits manifest.json. The archived study names it delivery.json.
    receipts = [kit/k for k in ('manifest.json', 'delivery.json') if os.path.lexists(kit/k)]
    require(len(receipts) == 1, 'expected one entrega manifest')
    path = receipts[0]
    require(not path.is_symlink() and path.is_file() and path.stat().st_size < 2**20,
            'invalid manifest')
    data = path.read_bytes()
    doc = json.loads(data)
    require((doc['version'], doc['frames'], doc['fps'], doc['sample_rate']) ==
            ('nex-delivery/1', FRAMES, FPS, RATE), 'unexpected delivery')
    for name in (MP4, MIX):
        require(digest(kit/name) == doc['sha256'][name], f'changed {name}')
    return hashlib.sha256(data).hexdigest()


def media(path, fmt):
    return ['-protocol_whitelist', 'file', '-f', fmt, '-i', path.resolve()]


def clock(movie, original):
    args = media(movie, 'mov' if original else 'matroska')
    fields = ('stream=codec_name,width,height,time_base,avg_frame_rate,sample_rate,channels,sample_fmt'
              ':frame=stream_index,pts,duration,pkt_duration,nb_samples')
    raw = subprocess.check_output(['ffprobe', '-v', 'error', *args, '-show_frames', '-show_streams',
                                   '-show_entries', fields, '-of', 'json'], timeout=60)
    doc = json.loads(raw)
    v, a = doc['streams']
    require((v['codec_name'], v['width'], v['height'], v['avg_frame_rate']) ==
            ('h264', 704, 396, '20/1'), 'unexpected video')
    require((a['codec_name'], a['sample_rate'], a['channels']) ==
            ('aac' if original else 'flac', '48000', 2), 'unexpected audio')
    if not original:
        require(a['sample_fmt'] == 's16', 'expected signed 16-bit FLAC')
    vt, at = Fraction(v['time_base']), Fraction(a['time_base'])
    frames = samples = 0
    for f in doc['frames']:
        if f['stream_index'] == 0:
            require(f['pts'] * vt * FPS == frames and
                    f.get('duration', f.get('pkt_duration', 0)) * vt * FPS == 1,
                    f'video clock at frame {frames}')
            frames += 1
        elif not original:
            # Ignore the preview's AAC priming/padding. The print has no
            # padding and every FLAC block must start at the next PCM pair.
            require(f['pts'] * at * RATE == samples and f['nb_samples'] > 0,
                    f'audio clock at sample {samples}')
            samples += f['nb_samples']
    require(frames == FRAMES and (original or samples == SAMPLES), 'wrong duration')
    return args


def h264(args):
    # Compare the elementary stream, including parameter sets, independently
    # of the container's length prefixes, packet offsets and time base.
    stream = subprocess.check_output([*FFMPEG, *args, '-map', '0:v:0', '-c:v', 'copy',
                                      '-bsf:v', 'h264_mp4toannexb', '-f', 'h264', 'pipe:1'], timeout=60)
    require(stream, 'empty H.264')
    return hashlib.sha256(stream).hexdigest()


def verify(kit, movie):
    """Verify an existing print independently of the mux step."""
    receipt = sources(kit)
    checksum = digest(movie)
    source = clock(kit/MP4, True)
    target = clock(movie, False)
    video = h264(source)
    require(video == h264(target), 'H.264 mismatch')
    with wave.open(str(kit/MIX), 'rb') as w:
        require(w.getparams()[:4] == (2, 2, RATE, SAMPLES), 'unexpected mix')
        expected = w.readframes(SAMPLES)
    pcm = subprocess.check_output([*FFMPEG, *target, '-map', '0:a:0', '-f', 's16le', 'pipe:1'],
                                  timeout=60)
    require(len(pcm) == SAMPLES * 4 and pcm == expected, 'PCM mismatch')
    require(checksum == digest(movie) and receipt == sources(kit), 'inputs changed')
    return dict(sha256=checksum, frames=FRAMES, samples=SAMPLES, bytes=movie.stat().st_size,
                pcm_sha256=hashlib.sha256(pcm).hexdigest(), h264_sha256=video)


def encode(kit):
    receipt = sources(kit)
    dst = kit/PRINT
    require(not os.path.lexists(dst), 'print already exists')
    with tempfile.TemporaryDirectory(dir=kit) as tmp:
        stage = Path(tmp)/PRINT
        subprocess.run([*FFMPEG, *media(kit/MP4, 'mov'), *media(kit/MIX, 'wav'),
                        '-map', '0:v:0', '-map', '1:a:0', '-map_metadata', '-1', '-map_chapters', '-1',
                        '-c:v', 'copy', '-c:a', 'flac', '-frame_size:a', '4608',
                        '-fflags', '+bitexact', '-flags:a', '+bitexact', stage.resolve()],
                       timeout=90, check=True)
        report = verify(kit, stage)
        require(receipt == sources(kit), 'delivery changed')
        # Atomic and exclusive even if a second writer just won the race.
        os.link(stage, dst)
        return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('kit', type=Path)
    p.add_argument('--verify', action='store_true', help='check the existing print without writing')
    a = p.parse_args()
    try:
        result = verify(a.kit, a.kit/PRINT) if a.verify else encode(a.kit)
    except (ValueError, KeyError, OSError, TypeError, EOFError, RecursionError, OverflowError,
            ZeroDivisionError, wave.Error, subprocess.SubprocessError) as exc:
        raise SystemExit('audio print failed: '+str(exc))
    print(json.dumps(result, separators=(',', ':')))
