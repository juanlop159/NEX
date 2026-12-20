"""Optional lossless Lumen export. Every original photo and PCM sample must survive."""
import hashlib
import json
from pathlib import Path
import subprocess
import wave

from chart import Image,digest,require
from finish import validate

FFMPEG=['ffmpeg','-v','error','-nostdin','-xerror','-threads','2']


def verify(movie,src,frames,mix):
    raw=subprocess.check_output(['ffprobe','-v','error','-of','json','-show_streams',movie],timeout=30)
    video,audio=json.loads(raw)['streams']
    require((video['codec_name'],video['width'],video['height'],video['pix_fmt'],
             video['avg_frame_rate'])==('ffv1',704,396,'bgr0','20/1') and
            (audio['codec_name'],audio['sample_rate'],audio['channels'])==('pcm_s16le','48000',2)
            and float(video['start_time'])==float(audio['start_time'])==0,'invalid master format')
    # Decode in presentation order without duplicating/dropping frames. Keep only
    # the hashes in memory, never a second 234 MB copy of the unpacked frames.
    hashes=subprocess.check_output([*FFMPEG,'-i',movie,'-map','0:v:0','-fps_mode','passthrough',
            '-pix_fmt','rgb24','-f','framehash','-hash','sha256','pipe:1'],text=True,timeout=120)
    rows=[line.split(',') for line in hashes.splitlines() if not line.startswith('#')]
    require('#tb 0: 1/20' in hashes.splitlines() and len(rows)==len(frames)==280,'master frame count or clock')
    sequence=hashlib.sha256()
    for k,row in enumerate(rows):
        path=validate(src/f'frame_{k:03d}.png',frames[k]['sha256'])
        with Image.open(path,formats=['PNG']) as im:
            require(im.mode=='RGB' and im.size==(704,396),'invalid source geometry')
            rgb=im.tobytes()
        require(list(map(int,row[:-1]))==[0,k,k,1,len(rgb)] and
                row[-1].strip()==hashlib.sha256(rgb).hexdigest(),f'master RGB mismatch at frame {k}')
        sequence.update(rgb)
    pcm=subprocess.check_output([*FFMPEG,'-i',movie,'-map','0:a:0','-f','s16le','pipe:1'],timeout=60)
    with wave.open(str(mix),'rb') as sound:
        require(len(pcm)==672000*4 and sound.readframes(672000)==pcm,'master PCM mismatch')
    return dict(format='ffv1/bgr0+pcm_s16le',rgb24_sha256=sequence.hexdigest(),
                pcm_sha256=hashlib.sha256(pcm).hexdigest(),verified_frames=280,verified_samples=672000)


def encode(stage,src,frames):
    movie=stage/'master.mkv'
    mix=stage/'resonance.wav'
    # Keep the sequence pattern relative so a '%' in a user path cannot affect it.
    subprocess.run([*FFMPEG,'-n','-framerate','20','-start_number','0','-start_number_range','1',
                    '-t','14','-i','frame_%03d.png','-i',mix,'-map','0:v:0','-map','1:a:0',
                    '-map_metadata','-1','-c:v','ffv1','-pix_fmt','bgr0','-level','3','-g','1',
                    '-slices','4','-slicecrc','1','-threads:v','4','-c:a','pcm_s16le',
                    '-fflags','+bitexact','-flags:v','+bitexact',movie],cwd=src,check=True,timeout=240)
    sha=digest(movie)
    evidence=verify(movie,src,frames,mix)
    validate(movie,sha)
    return sha,evidence
