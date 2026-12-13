"""Opt-in real-weight sequence gate: actual NEX PNGs and AVI, no external generation.
The independent PyTorch image oracle is separate. This tests batch/single-frame
identity and muxing, not semantic quality or a learned temporal architecture.
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import platform
import struct
import subprocess
import wave

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/creator_sd15_transition.nex"

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def chunks(data, start, end):
    while start < end:
        tag, size = struct.unpack_from("<4sI", data, start)
        body = start + 8
        assert body + size <= end
        yield tag, body, size
        start = body + size + size % 2
    assert start == end

def main():
    if not __debug__:
        raise SystemExit("assertions must be enabled")
    from clip_sd15_check import SHA as CLIP_SHA
    from sd15_spatial_check import SHA as UNET_SHA
    from taesd_check import SHA as DECODER_SHA, measured
    from nexvm_native import png_pixels
    from render_process import measure_render
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("nex","clip","unet","decoder","out"):
        ap.add_argument("--"+key, type=pathlib.Path, required=True)
    ap.add_argument("--timeout", type=int, default=14400)
    ap.add_argument("--phase", choices=("first","batch","full"), default="full",
                    help="first: one image; batch: three frames and AVI; full: also independent invocations")
    ap.add_argument("--latent-side", type=int, choices=(8,16), default=8)
    ap.add_argument("--steps", type=int, choices=range(2,33), default=2)
    ap.add_argument("--guidance", type=float, default=1)
    guide=ap.add_mutually_exclusive_group()
    guide.add_argument("--guidance-rescale",type=float,default=None)
    guide.add_argument("--guidance-rescale-keys-q8",type=pathlib.Path)
    ap.add_argument("--guidance-rescale-ease",type=int,choices=(0,1),default=None)
    ap.add_argument("--positive-context-keys",type=pathlib.Path)
    ap.add_argument("--negative-context-keys",type=pathlib.Path)
    ap.add_argument("--conditioning-ease",type=int,choices=(0,1),default=None)
    ap.add_argument("--frames",type=int,choices=range(2,121),default=3)
    ap.add_argument("--fps",type=int,default=12)
    sound=ap.add_mutually_exclusive_group()
    sound.add_argument("--audio-events",type=pathlib.Path,help="JSON list of physical modal events")
    sound.add_argument("--audio-string-designs",type=pathlib.Path,help="JSON list of material-derived string designs")
    sound.add_argument("--audio-score",type=pathlib.Path,help="JSON list of note rows")
    sound.add_argument("--audio-string-score",type=pathlib.Path,help="JSON list of material-derived note rows")
    tempo=ap.add_mutually_exclusive_group()
    tempo.add_argument("--audio-tempo-milli",type=int)
    tempo.add_argument("--audio-tempo-map",type=pathlib.Path)
    ap.add_argument("--audio-ticks-per-beat",type=int)
    ap.add_argument("--audio-tuning-mhz",type=int)
    ap.add_argument("--audio-room-taps",type=pathlib.Path,help="JSON list of stereo reflection taps")
    body=ap.add_mutually_exclusive_group()
    body.add_argument("--audio-body-modes",type=pathlib.Path)
    body.add_argument("--audio-plate-modes",type=pathlib.Path)
    body.add_argument("--audio-orthotropic-modes",type=pathlib.Path)
    motion=ap.add_mutually_exclusive_group()
    motion.add_argument("--pan", type=int, nargs=2, metavar=("DY","DX"),
                    help="opt-in integer world-space latent crop motion")
    motion.add_argument("--camera-path",type=pathlib.Path,help="JSON list of three-frame keyframes")
    motion.add_argument("--camera-path-q8",type=pathlib.Path,help="JSON keyframes in 1/256 latent pixels")
    ap.add_argument("--camera-ease",type=int,choices=(0,1),default=None)
    ap.add_argument("--hold-frame",type=int,
                    help="stationary control on the same world canvas")
    reuse_mode=ap.add_mutually_exclusive_group()
    reuse_mode.add_argument("--reuse-identical",action="store_true",
                    help="skip only consecutive identical world crops")
    reuse_mode.add_argument("--reuse-returned",action="store_true",help="reuse any earlier matching camera-path crop")
    ap.add_argument("--kv-across-frames",action="store_true",help="retain immutable projected text within batch")
    ap.add_argument("--kv-cache-bytes",type=int,default=0)
    ap.add_argument("--audit-batch",action="store_true",help="retain actual per-frame occupancy, not just planned totals")
    a = ap.parse_args()
    assert 4<=a.fps<=60 and 48000%a.fps==0 and a.frames<=10*a.fps
    assert a.hold_frame is None or 0<=a.hold_frame<a.frames
    assert not a.audit_batch or a.phase!="first"
    assert 0<=a.kv_cache_bytes<=67108864
    assert not a.kv_across_frames or (a.kv_cache_bytes>0 and a.phase!="first")
    moving=any(v is not None for v in (a.pan,a.camera_path,a.camera_path_q8))
    assert not a.reuse_returned or a.camera_path is not None or a.camera_path_q8 is not None
    assert moving or (a.hold_frame is None and not a.reuse_identical)
    keys=None
    keyfile=a.camera_path or a.camera_path_q8
    assert a.camera_ease is None or keyfile is not None
    if keyfile is not None:
        assert keyfile.stat().st_size<=65536
        keys=json.loads(keyfile.read_text())
        from sd15_camera_path import plan
        plan(a.latent_side,a.frames,keys,256 if a.camera_path_q8 else 1,a.camera_ease or 0)
    if a.pan is not None:
        assert all(abs(x)<=a.latent_side for x in a.pan)
    assert a.timeout > 0 and math.isfinite(a.guidance) and 0<=a.guidance<=30
    if a.guidance_rescale is not None:
        assert math.isfinite(a.guidance_rescale) and 0<=a.guidance_rescale<=1
        assert not a.guidance_rescale or a.guidance>1
    assert a.guidance_rescale_ease is None or a.guidance_rescale_keys_q8 is not None
    guide_keys=None
    if a.guidance_rescale_keys_q8 is not None:
        from sd15_guidance_curve import plan as guide_plan
        assert a.guidance>1 and a.guidance_rescale_keys_q8.stat().st_size<=65536
        guide_keys=json.loads(a.guidance_rescale_keys_q8.read_text())
        guide_plan(a.frames,guide_keys,a.guidance_rescale_ease or 0)
    context_job=dict(frames=a.frames,guidance=a.guidance,
                     positive_ids=[49406,3306,1002,49407],negative_ids=[49406,49407])
    for branch,path in (("positive",a.positive_context_keys),("negative",a.negative_context_keys)):
        if path is not None:
            assert path.stat().st_size<=65536
            keys=json.loads(path.read_text())
            assert isinstance(keys,list) and len(keys)>=2 and isinstance(keys[0],list) and len(keys[0])==2
            context_job[branch+"_context_keys"]=keys
            context_job[branch+"_ids"]=keys[0][1]
    if a.conditioning_ease is not None: context_job["conditioning_ease"]=a.conditioning_ease
    if a.kv_across_frames: context_job["kv_across_frames"]=1
    from sd15_conditioning_path import validate as validate_context,signature
    context_plans=validate_context(context_job)
    for key,path in (("audio_events",a.audio_events),("audio_string_designs",a.audio_string_designs),("audio_score",a.audio_score),("audio_string_score",a.audio_string_score)):
        if path is not None:
            assert path.stat().st_size<=65536
            context_job["audio_fps"]=a.fps
            context_job[key]=json.loads(path.read_text())
    for key,value in (("audio_tempo_milli",a.audio_tempo_milli),("audio_ticks_per_beat",a.audio_ticks_per_beat),("audio_tuning_mhz",a.audio_tuning_mhz)):
        if value is not None: context_job[key]=value
    if a.audio_tempo_map is not None:
        assert a.audio_tempo_map.stat().st_size<=65536
        context_job["audio_tempo_map"]=json.loads(a.audio_tempo_map.read_text())
    if a.audio_room_taps is not None:
        assert a.audio_room_taps.stat().st_size<=65536
        context_job["audio_room_taps"]=json.loads(a.audio_room_taps.read_text())
    for key,path in (("audio_body_modes",a.audio_body_modes),("audio_plate_modes",a.audio_plate_modes),("audio_orthotropic_modes",a.audio_orthotropic_modes)):
        if path is not None:
            assert path.stat().st_size<=65536
            context_job[key]=json.loads(path.read_text())
    from sd15_sequence_audio import plan as audio_plan,verify_manifest as verify_audio
    audio_plan(context_job,a.fps)
    exe = a.nex.resolve(strict=True)
    paths = [(a.clip.resolve(strict=True), CLIP_SHA, "clip-sd15.safetensors"),
             (a.unet.resolve(strict=True), UNET_SHA, "sd15-unet.safetensors"),
             (a.decoder.resolve(strict=True), DECODER_SHA, "taesd_decoder.safetensors")]
    for p, h, _ in paths:
        assert sha(p)==h, p
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    job = dict(context_job,seed=17,end_seed=73,steps=a.steps,latent_side=a.latent_side)
    if a.guidance_rescale: job["guidance_rescale"]=a.guidance_rescale
    if guide_keys is not None: job["guidance_rescale_keys_q8"]=guide_keys
    if a.guidance_rescale_ease is not None: job["guidance_rescale_ease"]=a.guidance_rescale_ease
    if moving:
        job["end_seed"]=job["seed"]
        if keys is None: job["pan"]=a.pan
        else: job["camera_path_q8" if a.camera_path_q8 else "camera_path"]=keys
        if a.hold_frame is not None:
            job["hold_frame"]=a.hold_frame
        if a.camera_ease is not None: job["camera_ease"]=a.camera_ease
        if a.reuse_identical: job["reuse_identical"]=1
        if a.reuse_returned: job["reuse_identical"]=2
    if a.kv_cache_bytes:
        job.update(kv_cache_bytes=a.kv_cache_bytes,kv_cache_policy=1)
    if a.kv_across_frames: job["kv_across_frames"]=1
    size=a.latent_side*8
    def setup(name):
        d=out/name
        d.mkdir()
        for p,_,target in paths:
            (d/target).symlink_to(p)
        (d/"sd15-transition.json").write_text(json.dumps(job))
        return d
    timings=[]
    def run(d, *args):
        label=f"{d.name}-{len(timings):02d}"
        print("Running "+label, flush=True)
        cmd=[str(exe),*map(str,args)]
        if a.audit_batch and len(args)>2 and args[0]=="run" and args[2]==6:
            log=out/(label+".stdout")
            metrics=measure_render(cmd,d,dict(os.environ,NEX_NO_UPDATE="1"),log,a.timeout)
            timings.append(dict(label=label,kind="audited_batch",log_sha256=sha(log),**metrics))
            (out/"timings.json").write_text(json.dumps(timings,indent=2))
            assert metrics["status"]=="completed",f"batch {metrics['status']}; inspect {log}"
            return log.read_text()
        stdout,metrics=measured(cmd,d,a.timeout)
        timings.append(dict(label=label,**metrics))
        (out/(label+".stdout")).write_text(stdout)
        (out/"timings.json").write_text(json.dumps(timings,indent=2))
        return stdout
    # Do not claim that a dirty tracked checkout corresponds exactly to HEAD.
    dirty=subprocess.check_output(["git","-C",str(ROOT),"status","--porcelain","--untracked-files=no"],text=True)
    if a.audit_batch: assert not dirty,"audited batch requires clean tracked source"
    identity=dict(tracked_worktree_clean=not bool(dirty),source_commit=subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
                  binary_sha256=sha(exe),weights={target:h for _,h,target in paths},job=job,
                  platform=platform.platform(),phase=a.phase)
    (out/"identity.json").write_text(json.dumps(identity,indent=2))
    if a.phase=="first":
        d=setup("first")
        planned=json.loads(run(d,"run",TOOL,-1,0))
        from sd15_camera_path import verify_camera_manifest
        verify_camera_manifest(job,planned)
        verify_audio(job,planned)
        assert json.loads(run(d,"run",TOOL,0,0))==planned
        image=d/"transition.png"
        assert png_pixels(image.read_bytes())[:2]==(size,size)
        report=dict(status="rendered_unverified",scope="single real-weight image; no independent pixel oracle",
                    **identity,manifest=planned,image_sha256=sha(image),timings=timings)
        (out/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))
        return
    d=setup("sequence")
    planned=json.loads(run(d,"run",TOOL,-2,a.fps))
    from sd15_camera_path import verify_camera_manifest
    verify_camera_manifest(job,planned)
    verify_audio(job,planned)
    batch_stdout=run(d,"run",TOOL,6 if a.audit_batch else 3,a.fps)
    observed=None
    if a.audit_batch:
        from sd15_batch_audit import parse_batch_audit
        observed=parse_batch_audit(batch_stdout,job,planned)
    else:
        assert json.loads(batch_stdout)==planned
    frames=sorted(d.glob("frame_*.png"))
    assert [p.name for p in frames]==[f"frame_{i:03d}.png" for i in range(a.frames)]
    # One matched single-frame render for each position, including the bridge.
    hashes=[]; deltas=[]; previous=None
    from sd15_camera_path import job_coords
    positions=job_coords(job) if moving else None
    from sd15_guidance_curve import strength_at
    def coords(i): return positions[i],strength_at(job,i),signature(context_plans,job["guidance"],i)
    previous_coords=None
    seen_rgb={}
    for i,p in enumerate(frames):
        got=png_pixels(p.read_bytes())
        assert got[:2]==(size,size)
        if a.phase=="full":
            single=setup("single-"+str(i))
            single_plan=json.loads(run(single,"run",TOOL,-1,i))
            verify_camera_manifest(job,single_plan,i)
            rendered=json.loads(run(single,"run",TOOL,0,i))
            verify_camera_manifest(job,rendered,i)
            verify_audio(job,single_plan); verify_audio(job,rendered)
            assert rendered==single_plan
            assert got==png_pixels((single/"transition.png").read_bytes())
        rgb=got[2]
        assert len(rgb)==size*size*3
        if previous is not None:
            delta=[abs(x-y) for x,y in zip(previous,rgb)]
            deltas.append(dict(from_frame=i-1,to_frame=i,mean_absolute_rgb_byte_delta=sum(delta)/len(delta),
                               identical_rgb_bytes=sum(x==0 for x in delta),total_rgb_bytes=len(delta)))
        if moving:
            position=coords(i)
            if previous_coords==position:
                assert rgb==previous,"equal crop must have identical decoded RGB"
            if position in seen_rgb: assert rgb==seen_rgb[position],"revisited crop must match earlier RGB"
            seen_rgb[position]=rgb
            previous_coords=position
        previous=rgb
        hashes.append(sha(p))
    if a.reuse_identical or a.reuse_returned:
        from sd15_camera_path import evaluated_indices
        count=len(evaluated_indices(job))
        assert planned["evaluated_frames"]==count and planned["reused_frames"]==a.frames-count
        assert planned["sequence_unet_calls"]==count*planned["unet_calls"]
    if a.kv_across_frames:
        evaluated=planned.get("evaluated_frames",a.frames)
        assert planned["planned_extra_avoided_kv_pairs"]==planned["planned_kv_pairs"]*(evaluated-1)
    from sd15_sequence_audio import verify_pcm
    from sd15_batch_evidence import check_avi
    pcm=verify_pcm(d/"resonance.wav",job,a.fps)
    run(d,"movie",".",a.fps,a.frames,"sequence.avi")
    check_avi(d/"sequence.avi",a.frames,a.fps,pcm)
    scope="batch/single RGB identity and synchronized AVI" if a.phase=="full" else "batch PNG dimensions and synchronized AVI only"
    report=dict(status="pass",scope=scope+"; no perceptual quality claim",**identity,
                timings=timings,manifest=planned,frame_sha256=hashes,adjacent_rgb_deltas=deltas,avi_sha256=sha(d/"sequence.avi"))
    if observed is not None:
        report["evidence_schema"]="nex-batch-evidence/1"
        report["batch_audit"]=observed
        report["wav_sha256"]=sha(d/"resonance.wav")
        from sd15_batch_evidence import verify
        verify(out,report)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
