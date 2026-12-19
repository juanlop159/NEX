"""Change one lead instrument on a trusted NEX study without rebuilding images."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from direction import STAGE, compile_job, content, packed
from film import picture_id, sources, sound
from depth_keys import publish
from portrait_cast import manifest
from render import digest
from worker import require

VOICES = {'piano':5, 'pad':2, 'pluck':1, 'cuerdas':1}


def inspect(path, frames):
    # Hash each compressed packet *and* its presentation order and timebase.
    # No video decoder, re-encode, network protocol or external reference.
    probe = subprocess.check_output([
        'ffprobe','-v','error','-protocol_whitelist','file','-f','mov',
        '-show_streams','-show_packets','-show_data_hash','sha256','-show_entries',
        'stream=index,codec_name,width,height,time_base,avg_frame_rate,duration,sample_rate,channels,extradata_hash:'
        'packet=stream_index,pts,dts,duration,data_hash','-of','json',path], timeout=60)
    data = json.loads(probe)
    v,a = data['streams']
    require((v['codec_name'],v['width'],v['height'],v['avg_frame_rate']) ==
            ('h264',512,512,'20/1'),'expected the NEX video track')
    require((a['codec_name'],a['sample_rate'],a['channels']) == ('aac','48000',2)
            and float(a['duration']) == float(v['duration']) == frames/20,'invalid soundtrack or clock')
    packets = [p for p in data['packets'] if p['stream_index'] == v['index']]
    require(len(packets) == frames and all(p['data_hash'].startswith('SHA256:') for p in packets)
            and v['extradata_hash'].startswith('SHA256:'),'missing video packets')
    return content([v,packets])


def rescore(a):
    start = time.monotonic()
    os.environ['NEX_NO_UPDATE'] = '1'
    base = a.source
    job = manifest(base/'job.json')
    r = manifest(base/'result.json')
    movie = base/'film.mp4'
    src = sources()
    require(r['version'] == 'nex-soundstage/1' and r['mode'] == 'film'
            and digest(base/'job.json') == r['job_sha256']
            and r['picture_id'] == picture_id(job,src),'incompatible film or job')
    require(movie.is_file() and not movie.is_symlink() and movie.stat().st_size <= 128*2**20
            and digest(movie) == r['exports']['film.mp4'],'altered or missing MP4')
    voice = VOICES[a.instrument]
    require(job['sound']['voice'] != voice,'choose a different lead')
    job['sound']['voice'] = voice
    _,_,cue = compile_job(a.nex,job)
    n = cue['frames']
    require(len(r['images']) == n and r['plan']['frames'] == n,'frame count mismatch')
    plan = dict(frames=n,seconds=n/20,voice=voice,decode_frames=0,unet_steps=0,render=a.render)
    print(packed(plan),flush=True)
    if not a.render:
        return
    require(a.out and not a.out.exists() and not a.out.is_symlink(),'fresh output needed')
    require(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg and ffprobe required')
    prev = digest(base/'result.json')
    nex = digest(a.nex)
    track = inspect(movie,n)
    a.out.mkdir(parents=True,exist_ok=False)
    publish(a.out/'job.json',job)
    audio = sound(a,cue)
    output = a.out/'film.mp4'
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-protocol_whitelist','file','-f','mov',
                    '-i',movie,'-i',a.out/'resonance.wav','-map','0:v:0','-map','1:a:0',
                    '-c:v','copy','-c:a','aac','-b:a','256k','-movflags','+faststart',output],
                   check=True,timeout=90)
    require(track == inspect(output,n),'changed video payload or timing')
    require(prev == digest(base/'result.json') and digest(movie) == r['exports']['film.mp4']
            and digest(base/'job.json') == r['job_sha256'] and src == sources()
            and nex == digest(a.nex),'input changed')
    receipt = dict(version='nex-rescore/1',source_result=prev,source_mp4=digest(movie),
                   packets_and_clock=track,mp4=digest(output),job_sha256=digest(a.out/'job.json'),
                   nex=nex,script=digest(Path(__file__)),source=src,plan=plan,sound=audio,
                   elapsed_s=time.monotonic()-start)
    publish(a.out/'result.json',receipt)
    print(packed(dict(seconds=receipt['elapsed_s'],mp4=receipt['mp4'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('instrument',choices=VOICES)
    p.add_argument('--nex',required=True,type=Path)
    p.add_argument('--source',type=Path,default=STAGE/'study/film')
    p.add_argument('--render',action='store_true')
    p.add_argument('--out',type=Path)
    try:
        rescore(p.parse_args())
    except (ValueError,OSError,TypeError,KeyError,subprocess.CalledProcessError) as exc:
        p.error(str(exc))
