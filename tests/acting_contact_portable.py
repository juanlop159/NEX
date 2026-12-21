"""Check the same smile thresholds on native and scalar FFmpeg output."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from acting_contact_movie import compare, measure, summarize, N
from acting_movie import read, sha
from wide_export import FFMPEG, movie, packets, audio_hash
from film import encode_mp4


def decode(path, source, centers, portable_cpu):
    args = ['-cpuflags','0'] if portable_cpu else []
    command = [*FFMPEG,*args,*movie(path),'-map','0:v:0','-fps_mode','passthrough',
               '-pix_fmt','rgb24','-threads','1','-f','rawvideo','-']
    samples, errors = [], []
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            for k, x in enumerate(centers):
                with Image.open(source/f'frame_{k:03}.png', formats=['PNG']) as pic:
                    assert pic.mode == 'RGB' and pic.size == (512,512)
                    ref = np.asarray(pic, dtype=np.int16)
                raw = proc.stdout.read(ref.size)
                assert len(raw) == ref.size
                pixels = np.frombuffer(raw,np.uint8).reshape(ref.shape).astype(np.int16)
                mae = float(np.abs(pixels-ref).mean())
                assert mae < 5, ('decoded frame MAE',path.name,k,mae)
                errors.append(mae)
                samples.append(measure(pixels,x))
            assert not proc.stdout.read(1) and proc.wait(timeout=30) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
    return samples, dict(mean=float(np.mean(errors)), worst=max(errors))


def verify(control, variant, output=None):
    sources = [control,variant]
    a,b = [read(folder/'result.json') for folder in sources]
    compare(a,b)
    assert len(a['frames']) == len(b['frames']) == N
    if output:
        output.mkdir(exist_ok=False)
    paths = []
    for name, folder, doc in zip(('control','variant'),sources,(a,b)):
        for k, row in enumerate(doc['frames']):
            assert row['tick'] == k and sha(folder/f'frame_{k:03}.png') == row['sha256']
        if output:
            path = output/(name+'.mp4')
            track = variant/'resonance.wav'
            assert sha(track) == doc['audio']['stems']['resonance']
            encode_mp4(folder, track.resolve(), path.resolve(), portable=True)
        else:
            path = folder/'film.mp4'
            assert sha(path) == doc['exports']['film.mp4']
        paths.append(path)
    audio = [packets(p,N,(512,512)) for p in paths]
    assert audio[0] == audio[1] and len(audio[0][1]) == 658
    centers = [262+round(90*np.sin(np.deg2rad(row['signal'][4]))) for row in a['frames']]
    report = dict(frames=N, reencoded=bool(output), movies=[sha(p) for p in paths],
                  audio=audio_hash(audio[0]), bytes=[p.stat().st_size for p in paths])
    failed = []
    for label in ('native','scalar'):
        (first,err1),(second,err2) = [decode(p,f,centers,label=='scalar') for p,f in zip(paths,sources)]
        k = min(range(N), key=lambda i:first[i][0])
        info = report[label] = dict(lowest_frame=k, lowest_area=first[k][0], mae=[err1,err2])
        try:
            info['audit'] = summarize(label,list(zip(first,second)))
        except AssertionError as error:
            info['failure'] = str(error)
            failed.append(label)
    print(json.dumps(report, allow_nan=False),flush=True)
    assert not failed, ('failed decoder paths',failed)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('enable assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('control', type=Path)
    parser.add_argument('variant', type=Path)
    parser.add_argument('--reencode',type=Path,help='fresh output from the verified originals')
    args = parser.parse_args()
    verify(args.control,args.variant,args.reencode)
