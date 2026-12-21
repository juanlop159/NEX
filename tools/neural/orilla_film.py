"""Re-predict the last four denoising steps for every intermediate head pose."""
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image

from dupla import HERE, digest, fingerprint, publish, require, rgb8, vector
from head_turn import project, displacement, resample
from orilla_state import advance
from portrait_take import decoder
from orilla_neck import extend


def guide_features(reference, current, flow, grid):
    # Decoder features have four samples along each axis of a latent cell.
    # Keep the independently refined view on newly visible or hidden patches.
    source, visibility = resample(reference, flow, 2)
    q = np.clip(visibility[...,1:2]*8, 0, 1)
    alpha = .97*q*q*(3-2*q)
    # Interpolation across the occlusion boundary must not reopen hidden cells.
    hidden = (grid[...,6] > 0) & (grid[...,4] == 0)
    alpha[hidden.repeat(2, axis=0).repeat(2, axis=1)] = 0
    return current + alpha*(source-current)


def render(a, tmp, host, sampler, eye, checkpoint, anchor, lighting):
    output = a.out
    prog = HERE/'orilla_clock.nex'
    ratios, loudness = subprocess.check_output([a.nex,'run',prog,str(a.giro),'1'],
                                               cwd=output, timeout=90).splitlines()
    clock = vector(ratios, 24)
    require(clock[0] == 0 and clock[-1] == 1 and np.all(np.diff(clock)>0), 'invalid turn')
    cfg = SimpleNamespace(nex=a.nex, width=512, height=512)
    head = dict(start=[*eye,0], finish=[*eye,a.giro])
    raw, history = checkpoint
    prepare, tail = decoder(a.weights/'taesd_decoder.safetensors', a.backend)
    reference = prepare(anchor[0])
    with Image.open(output/'scene.png') as first:
        require(np.array_equal(rgb8(tail(reference)), np.asarray(first)), 'decoder anchor mismatch')
    records = []
    calls = 0
    for frame, fraction in enumerate(clock):
        grid, proof = project(cfg, tmp, head, float(fraction))
        dest = output/f'pose_{frame:02}.png'
        if frame == 0:
            # The first four refinements have already run in background().
            origin = grid
            shutil.copyfile(output/'scene.png', dest)
            trace = []
            detail = reference
        else:
            flow = displacement(origin, grid, head)
            if a.cuello:
                flow = extend(flow, grid, eye, proof['yaw'])
            # Transport a four-channel noisy field AND its clean multistep
            # prediction, never a decoded frame. Use the same source every time.
            state = np.concatenate([raw[0], history[0]], axis=-1)
            warped, _ = resample(state, flow, 8)
            x, prev = np.split(warped[None], 2, axis=-1)
            trace = []
            for step in range(16,20):
                x, prev = advance(host, sampler, 1, step, x, prev)
                trace.append(fingerprint(x))
                calls += 1
            detail = guide_features(reference, prepare((x+lighting)[0]), flow, grid)
            Image.fromarray(rgb8(tail(detail))).save(dest)
        records.append(dict(tick=frame, sample=frame*3000, projection=proof,
                            refinements=trace, features=fingerprint(detail), png=digest(dest)))
    require(calls == 92, 'unexpected number of additional refinements')
    movie = output/'turn.mp4'
    cmd = ['ffmpeg','-nostdin','-v','error','-n','-framerate','16','-start_number','0',
           '-i','pose_%02d.png','-i','mix.wav','-map','0:v','-map','1:a','-c:v','libx264',
           '-threads','2','-preset','fast','-crf','15','-pix_fmt','yuv420p','-c:a','aac',
           '-b:a','192k','-movflags','+faststart','turn.mp4']
    subprocess.run(cmd, cwd=output, check=True, timeout=120)
    files = ['orilla_clock.nex','orilla_film.py','head.nex','head_turn.py','articulation.py','portrait_take.py','orilla_neck.py']
    doc = dict(version='nex-orilla-turn/1', fps=16, rate=48000, samples=72000,
               unet=calls, head=head, neck=a.cuello, signature=[fingerprint(z) for z in checkpoint],
               lufs=float(loudness), records=records, wav=digest(output/'mix.wav'),
               movie=digest(movie), sources={s:digest(HERE/s) for s in files})
    publish(output/'turn.json', doc)
    return dict(unet=calls, file=digest(output/'turn.json'))
