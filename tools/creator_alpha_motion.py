#!/usr/bin/env python3
"""Animate a verified gallery still using NEX camera planes, not learned video."""
import argparse,os,struct,subprocess,sys,tempfile,wave
from pathlib import Path
from creator_alpha import inspect,manifest
from creator_alpha_plan import project
from vision_io import (HOST,ROOT,check_image,digest,emit,exclusive,identity,parse,publish,read,require,save,sha)
CAMERA="tools/creator_camera.nex"
from vision import ENTRIES as VISION_ENTRIES

PRESETS={"push-in":([0,0,1,0],[0,0,1.25,0]),
         "drift":([-.035,0,1.15,0],[.035,0,1.15,0]),
         "pull-back":([0,0,1.25,0],[0,0,1,0])}
def camera_plan(row,preset,seconds,fps):
    require(preset in PRESETS and type(seconds) is int and seconds in (2,4) and type(fps) is int and fps in (12,24),"invalid motion preset")
    w,h=row["job"]["width"],row["job"]["height"];n=seconds*fps
    start,finish=PRESETS[preset]
    return dict(width=w,height=h,fps=fps,frames=n,start=start,finish=finish,foreground=0,
                background_parallax=1,foreground_parallax=1,matte=[0,0,0])
def execute(binary,work,*args):
    q=subprocess.run([str(binary),*map(str,args)],cwd=work,env=dict(os.environ,NEX_NO_UPDATE="1"),capture_output=True,timeout=1800)
    require(q.returncode==0,"NEX camera or AVI export failed: "+q.stderr.decode("utf-8",errors="replace")[-2000:])
    return q.stdout
def avi_packets(data,n,fps):
    require(len(data)>=12 and data[:4]==b"RIFF" and data[8:12]==b"AVI " and struct.unpack_from("<I",data,4)[0]==len(data)-8,"invalid AVI header")
    def chunks(start,end):
        while start<end:
            require(start+8<=end,"truncated AVI chunk")
            tag=data[start:start+4];size=struct.unpack_from("<I",data,start+4)[0];body=start+8
            require(body+size+(size%2)<=end,"invalid AVI chunk size")
            yield tag,body,size
            start=body+size+(size%2)
        require(start==end,"invalid AVI alignment")
    movi=[(b,s) for t,b,s in chunks(12,len(data)) if t==b"LIST" and data[b:b+4]==b"movi"]
    require(len(movi)==1,"missing AVI media list")
    b,s=movi[0];packets=list(chunks(b+4,b+s))
    require([t for t,_,_ in packets]==[b"00dc",b"01wb"]*n,"wrong AVI packet sequence")
    for t,b,s in packets:
        if t==b"01wb":require(s==4*48000//fps and data[b:b+s]==bytes(s),"invalid silent AVI audio")
        else:require(s>4 and data[b:b+2]==b"\xff\xd8" and data[b+s-2:b+s]==b"\xff\xd9","invalid JPEG packet")
def motion(root,variant,preset,seconds,fps,binary,out):
    binary=binary.resolve(strict=True);root=root.resolve(strict=True);out=out.absolute()
    require(not out.resolve().is_relative_to(root),"motion output cannot occupy the source gallery")
    require(out.parent.is_dir() and not out.exists() and not out.is_symlink(),"motion output must be a new directory in an existing parent")
    # Gallery lock makes source validation and snapshot one transaction.
    with exclusive(root.absolute(),True):
        raw=read(root/"project.json",8192);spec=project(raw);manifest(root,raw,spec,True)
        status=inspect(root,spec)
        matches=[(r,s) for r,s in zip(spec["variants"],status["variants"]) if r["id"]==variant]
        require(len(matches)==1 and matches[0][1]["status"]=="rendered","choose a rendered gallery variant")
        row,st=matches[0];image=read(root/st["image"],2*1024*1024)
        require(check_image(image,row["job"])==st["png_sha256"],"source image changed")
    camera=camera_plan(row,preset,seconds,fps);runtime=identity(binary,[CAMERA,"tools/creator_alpha_motion.py","tools/creator_alpha.py","tools/creator_alpha_plan.py",*VISION_ENTRIES])
    # Stage into a fresh sibling temporary directory; publish only a verified result.
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".nex-motion-") as tmp:
        d=Path(tmp);work=d/"clip";work.mkdir()
        publish(work/"background.png",image);save(work/"camera.json",camera)
        expected=dict(width=camera["width"],height=camera["height"],fps=fps,frames=camera["frames"],audio_rate=48000,camera="layered-2.5d")
        require(parse(execute(binary,work,"run",ROOT/CAMERA,-1))==expected,"camera preflight differs")
        require(parse(execute(binary,work,"run",ROOT/CAMERA,0))==expected,"camera manifest differs")
        n=camera["frames"];names=[f"frame_{i:03}.png" for i in range(n)]
        require(sorted(p.name for p in work.glob("frame_*.png"))==names,"frame sequence differs")
        hashes=[check_image(read(work/name,2*1024*1024),camera) for name in names]
        require(len(set(hashes))>1,"camera produced identical frames; use another source or preset")
        with wave.open(str(work/"resonance.wav"),"rb") as a:
            require((a.getnchannels(),a.getsampwidth(),a.getframerate(),a.getnframes())==(2,2,48000,n*48000//fps),"invalid WAV format or duration")
            require(a.readframes(a.getnframes())==bytes(n*48000//fps*4),"expected silent WAV")
        execute(binary,work,"movie",".",fps,n,"clip.avi")
        avi=read(work/"clip.avi",128*1024*1024);avi_packets(avi,n,fps)
        require(identity(binary,[CAMERA,"tools/creator_alpha_motion.py","tools/creator_alpha.py","tools/creator_alpha_plan.py",*VISION_ENTRIES])==runtime,"motion runtime changed")
        report=dict(schema="nex-creator-alpha-motion/1",kind="procedural-camera-from-neural-still",
                    source_project_sha256=spec["project_sha256"],source_variant=variant,source_png_sha256=st["png_sha256"],
                    preset=preset,camera=camera,runtime=runtime,frame_sha256=hashes,
                    audio_sha256=digest(work/"resonance.wav"),avi_sha256=sha(avi),
                    duration_seconds=seconds,output="clip.avi",quality="unverified",learned_video=False)
        save(work/"motion-result.json",report)
        # mkdir reserves the destination even against another cooperative writer;
        # rename only over our empty reservation. Failed reservations remain empty.
        out.mkdir(mode=0o700);os.rename(work,out)
    return report
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("gallery",type=Path)
    p.add_argument("--variant",required=True);p.add_argument("--preset",choices=PRESETS,default="push-in")
    p.add_argument("--seconds",type=int,choices=(2,4),default=2);p.add_argument("--fps",type=int,choices=(12,24),default=12)
    p.add_argument("--nex",type=Path,default=HOST);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    try:emit("motion_rendered",**motion(a.gallery,a.variant,a.preset,a.seconds,a.fps,a.nex,a.out))
    except KeyboardInterrupt:emit("interrupted");return 130
    except (OSError,ValueError,TypeError,KeyError,struct.error,wave.Error,subprocess.SubprocessError) as exc:emit("error",detail=str(exc));return 1
    return 0
if __name__=="__main__":sys.exit(main())
