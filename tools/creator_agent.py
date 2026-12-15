#!/usr/bin/env python3
"""Local assistant-facing media contract; reuses Creator, never calls a remote API."""
import argparse
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import creator_alpha
import creator_alpha_motion
import creator_alpha_probe
import vision
from creator_alpha_plan import PRESETS, project
from vision_io import HOST, canonical, emit, exclusive, parse, read, require

SCHEMA = "nex-creator-agent/1"

def capabilities():
    return dict(schema=SCHEMA, kind="capability-catalog", installation_verified=False,
                network_required=False, runtime="experimental hosted NEX",
                image=dict(available_in_source=True, model="local-sd15-vision",
                           presets={k:dict(width=w,height=h,steps=n,guidance=g)
                                    for k,(w,h,n,g) in PRESETS.items()},
                           max_variants=4, prompt_encoding="ASCII", quality="unverified",
                           output="PNG", assets="separately acquired pinned weights and tokenizer",
                           inference_requires_capability_probe=True),
                camera_video=dict(available_in_source=True, learned=False,
                                  requires="rendered gallery variant", output="MJPEG/PCM AVI",
                                  presets=sorted(creator_alpha_motion.PRESETS),
                                  seconds=[2,4], fps=[12,24], audio="silence"),
                learned_video=dict(available_in_source=False, output=None),
                image_edit=dict(available_in_source=False, output=None),
                policy=dict(remote_fallback=False, auto_download=False,
                            auto_install=False, quality_claim=False))

def compile_request(raw):
    require(len(raw)<=8192,"request exceeds 8192 bytes")
    request=parse(raw)
    require(type(request) is dict and request.get("schema")==SCHEMA,
            "invalid assistant request schema")
    kind=request.get("kind")
    require(type(kind) is str,"invalid media kind")
    if kind=="learned-video":
        raise ValueError("learned video is not implemented; no procedural fallback")
    if kind=="image-edit":
        raise ValueError("image editing is not implemented by this contract")
    require(kind=="image","unsupported media kind; camera-video requires explicit camera command")
    require(set(request)=={"schema","kind","prompt","negative","preset","seeds"},
            "invalid image request fields")
    raw_project=canonical(dict(schema="nex-creator-alpha/1",
                               **{k:request[k] for k in ("prompt","negative","preset","seeds")}))+b"\n"
    spec=project(raw_project)
    return raw_project,spec

def plan_request(raw):
    payload,spec=compile_request(raw)
    return dict(schema=SCHEMA,kind="image-plan",project=parse(payload),
                plan=spec,inference_executed=False,quality="unverified",
                next_action="probe local assets and backend before rendering")

def probe_request(raw, args):
    payload,_=compile_request(raw)
    with tempfile.TemporaryDirectory(prefix="nex-agent-probe-") as tmp:
        project_path=Path(tmp)/"project.json"
        project_path.write_bytes(payload)
        return creator_alpha_probe.probe(project_path,args.nex,args.weights,args.tokenizer)

def render_request(raw, args):
    payload,spec=compile_request(raw)
    return creator_alpha.render(args,payload,spec)

def status_request(out):
    with exclusive(out.absolute(),True):
        raw=read(out/"project.json",8192)
        spec=project(raw)
        creator_alpha.manifest(out,raw,spec,True)
        return creator_alpha.inspect(out,spec)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="mode",required=True)
    modes.add_parser("capabilities")
    for name in ("plan","probe","render"):
        s=modes.add_parser(name)
        s.add_argument("request",type=Path)
        if name in ("probe","render"):
            s.add_argument("--nex",type=Path,default=HOST)
            for field in ("weights","tokenizer"):
                s.add_argument("--"+field,type=Path,required=True)
        if name=="render":
            s.add_argument("--out",type=Path,required=True)
            s.add_argument("--resume",action="store_true")
            s.add_argument("--audit",action="store_true")
            s.add_argument("--max-steps",type=int,choices=range(1,33),default=32)
            s.add_argument("--variants",type=int,choices=range(1,5),default=1)
    s=modes.add_parser("status")
    s.add_argument("--out",type=Path,required=True)
    s=modes.add_parser("camera")
    s.add_argument("gallery",type=Path)
    s.add_argument("--variant",required=True)
    s.add_argument("--preset",choices=creator_alpha_motion.PRESETS,required=True)
    s.add_argument("--seconds",type=int,choices=(2,4),default=2)
    s.add_argument("--fps",type=int,choices=(12,24),default=12)
    s.add_argument("--nex",type=Path,default=HOST)
    s.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    signal.signal(signal.SIGTERM,vision.interrupted)
    try:
        if a.mode=="capabilities":
            emit("capabilities",**capabilities())
        elif a.mode=="status":
            emit("gallery_status",**status_request(a.out))
        elif a.mode=="camera":
            emit("motion_rendered",**creator_alpha_motion.motion(a.gallery,a.variant,a.preset,a.seconds,a.fps,a.nex,a.out))
        else:
            raw=read(a.request,8192)
            if a.mode=="plan":
                emit("agent_plan",**plan_request(raw))
            elif a.mode=="probe":
                emit("probe",**probe_request(raw,a))
            else:
                emit("gallery_status",**render_request(raw,a))
    except KeyboardInterrupt:
        emit("interrupted");return 130
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,subprocess.SubprocessError) as exc:
        emit("error",detail=str(exc));return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
