"""Host-side 16:9 H.264 export. Reuse the directed movie's timed AAC packets."""
from fractions import Fraction
import hashlib
import json
import subprocess

import numpy as np
from PIL import Image

SIZE=(896,504)
FFMPEG=['ffmpeg','-nostdin','-v','error','-xerror','-filter_threads','1']


def require(ok,message):
    if not ok:
        raise ValueError(message)


def movie(path):
    require(path.is_file() and not path.is_symlink(),'missing or linked movie')
    return ['-protocol_whitelist','file','-f','mov','-threads','2','-i',path.resolve()]


def frames(folder,n):
    require(type(n) is int and n in (160,280),'expected 160 or 280 frames')
    require(folder.is_dir() and not folder.is_symlink(),'expected wide frame directory')
    paths=[folder/f'frame_{k:03d}.png' for k in range(n)]
    require(set(folder.glob('frame_*.png'))==set(paths)
            and all(p.is_file() and not p.is_symlink() for p in paths),'invalid frame sequence')
    return paths


def packets(path,n,size):
    # Include the AAC priming packet, decoder configuration and sample-clock fields.
    fields=('stream=codec_name,width,height,pix_fmt,avg_frame_rate,time_base,start_pts,'
            'duration_ts,nb_frames,sample_rate,channels,extradata_hash'
            ':packet=stream_index,pts,dts,duration,size,data_hash')
    probe=['ffprobe','-v','error',*movie(path)]
    doc=json.loads(subprocess.check_output([*probe,'-show_streams','-show_packets',
        '-show_entries',fields,'-show_data_hash','sha256','-of','json'],timeout=60))
    v,a=doc['streams']
    vt=Fraction(v['time_base'])
    require(v['codec_name']=='h264' and v['pix_fmt']=='yuv420p' and (v['width'],v['height'])==size
            and v['avg_frame_rate']=='20/1' and int(v['nb_frames'])==n and v['start_pts']==0
            and v['duration_ts']*vt==Fraction(n,20),'wrong video format or clock')
    require(a['codec_name']=='aac' and a['sample_rate']=='48000' and a['channels']==2
            and a['time_base']=='1/48000' and a['start_pts']==0 and a['duration_ts']==n*2400
            and a.get('extradata_hash'),'wrong audio format or clock')
    audio=[p for p in doc['packets'] if p['stream_index']==1]
    require(audio and len(audio)==int(a['nb_frames']),'missing AAC packets')
    sample=audio[0]['pts']
    for p in audio:
        require(p.get('data_hash') and int(p['size'])>0 and p['pts']==p['dts']==sample
                and 0<p['duration']<=1024,'invalid AAC packet or clock')
        sample+=p['duration']
    require(sample==n*2400,'wrong final AAC sample')
    # Decode in display order. MP4 packet order alone can be misleading with B-frames.
    decoded=json.loads(subprocess.check_output([*probe,'-select_streams','v:0','-show_frames',
        '-show_entries','frame=pts,duration,pkt_duration','-of','json'],timeout=60))['frames']
    require(len(decoded)==n and all(f['pts']*vt*20==k and
            f.get('duration',f.get('pkt_duration',0))*vt*20==1
            for k,f in enumerate(decoded)),'wrong frame count or timestamps')
    return a,audio


def audio_hash(source):
    data=json.dumps(source,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(data).hexdigest()


def verify(folder,original,n):
    """Check all PNGs, the final decoded frame, clock, and exact audio transfer."""
    paths=frames(folder,n)
    target=folder/'film.mp4'
    source=packets(original,n,(512,512))
    require(packets(target,n,SIZE)==source,'different AAC or timing')
    args=[*FFMPEG,*movie(target)]
    pcm=subprocess.check_output([*args,'-map','0:a:0','-f','s16le','-'],timeout=60)
    require(n*2400*4<=len(pcm)<(n*2400+1024)*4,'wrong decoded audio length')
    rgb=hashlib.sha256()
    peak=0.
    cmd=[*args,'-map','0:v:0','-fps_mode','passthrough','-pix_fmt','rgb24',
         '-threads','1','-f','rawvideo','-']
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as pipe:
        try:
            for k,path in enumerate(paths):
                with Image.open(path,formats=['PNG']) as image:
                    require(image.mode=='RGB' and image.size==SIZE,f'invalid wide PNG {k}')
                    raw=image.tobytes()
                rgb.update(raw)
                data=pipe.stdout.read(len(raw))
                require(len(data)==len(raw),f'missing decoded frame {k}')
                error=np.subtract(np.frombuffer(data,np.uint8),np.frombuffer(raw,np.uint8),dtype=np.int16)
                last=float(np.abs(error).mean())
                require(last<5,f'decoded frame {k} MAE {last}')
                peak=max(peak,last)
            require(not pipe.stdout.read(1) and pipe.wait(timeout=30)==0,'incomplete video decode')
        finally:
            if pipe.poll() is None:
                pipe.kill()
    digest=hashlib.sha256()
    with target.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            digest.update(block)
    return dict(mp4=digest.hexdigest(),rgb=rgb.hexdigest(),frames=n,samples=n*2400,
                packets=len(source[1]),aac_packets_sha256=audio_hash(source),
                max_frame_mae=peak,last_frame_mae=last)


def export(folder,original,n):
    """Write once into the caller's private staging directory."""
    target=folder/'film.mp4'
    require(not target.exists() and not target.is_symlink(),'wide movie already exists')
    frames(folder,n)
    source=packets(original,n,(512,512))
    subprocess.run([*FFMPEG,'-n','-framerate','20','-start_number','0','-threads','1','-i',
                    'frame_%03d.png',*movie(original),'-map','0:v:0','-map','1:a:0',
                    '-c:v','libx264','-pix_fmt','yuv420p','-crf','15','-preset','fast',
                    '-threads','3','-c:a','copy','-movflags','+faststart','film.mp4'],
                   cwd=folder,check=True,timeout=300)
    result=verify(folder,original,n)
    require(result['aac_packets_sha256']==audio_hash(source),'source audio changed during export')
    return result
