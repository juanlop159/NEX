"""Actual hosted NEX camera/mux end to end on a synthetic verified gallery still."""
import argparse,pathlib,tempfile
from unittest.mock import patch
from creator_alpha_check import fixture,fake_assets,refused
import vision
from creator_alpha import render
from creator_alpha_motion import motion,avi_packets
from vision_io import digest,read
def main():
    if not __debug__:raise SystemExit("assertions required")
    p=argparse.ArgumentParser();p.add_argument("nex",type=pathlib.Path);a=p.parse_args()
    exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);job,raw,spec,args=fixture(d,variants=1)
        with fake_assets(),patch.object(vision,"emit"):
            s=render(args,raw,spec);assert s["variants"][0]["status"]=="rendered"
            source=args.out/"image-01"/"sd15.png";frozen=source.read_bytes()
            refused(motion,args.out,"image-02","push-in",2,12,exe,d/"pending")
            assert not (d/"pending").exists()
            q=motion(args.out,"image-01","push-in",2,12,exe,d/"clip")
            assert q["learned_video"] is False and q["duration_seconds"]==2 and len(q["frame_sha256"])==24
            assert q["frame_sha256"][0]!=q["frame_sha256"][-1]
            assert q["avi_sha256"]==digest(d/"clip"/"clip.avi")
            assert q["source_png_sha256"]==digest(source) and source.read_bytes()==frozen
            assert digest(d/"clip"/"frame_000.png")==q["frame_sha256"][0]
            avi=read(d/"clip"/"clip.avi",128*1024*1024);avi_packets(avi,24,12)
            refused(avi_packets,avi[:-1],24,12)
            refused(motion,args.out,"image-01","push-in",2,12,exe,d/"clip")
            source.write_bytes(frozen[:-1]);refused(motion,args.out,"image-01","push-in",2,12,exe,d/"bad");source.write_bytes(frozen)
            assert not (d/"bad").exists()
    print("PASS creator alpha motion: actual NEX camera + AVI, source verification, packet counts and preserved output")
if __name__=="__main__":main()
