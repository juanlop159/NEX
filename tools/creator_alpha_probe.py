#!/usr/bin/env python3
"""Check the local Creator installation and tokenize a project before running inference."""
import argparse,signal,subprocess,sys,tempfile
from pathlib import Path
import vision
from vision_capabilities import capabilities
from creator_alpha_plan import project
from vision_io import HOST,TOKENIZER,WEIGHTS,emit,identity,read,require

def probe(project_path,binary,weights,tokenizer):
    raw=read(project_path,8192);spec=project(raw);binary=binary.resolve(strict=True)
    host=capabilities(binary)
    watched={binary:vision.stamp(binary)}
    ids_files=vision.watched_assets(tokenizer,TOKENIZER,watched)
    weight_files=vision.watched_assets(weights,WEIGHTS,watched)
    runtime=identity(binary,vision.ENTRIES)
    for source in runtime["sources"]:watched[vision.ROOT/source]=vision.stamp(vision.ROOT/source)
    with tempfile.TemporaryDirectory(prefix="nex-alpha-probe-") as tmp:
        d=Path(tmp);work=d/"work";logs=d/"logs";work.mkdir();logs.mkdir()
        ids,metrics=vision.tokenize(binary,spec["variants"][0]["job"],ids_files,work,logs)
    require(identity(binary,vision.ENTRIES)==runtime,"runtime changed during probe")
    for path,original in watched.items():require(vision.stamp(path)==original,"input changed during probe")
    # Counts exclude BOS, EOS and trailing EOS padding.
    return dict(schema="nex-creator-alpha-probe/1",status="assets-and-tokenizer-verified",
                project_sha256=spec["project_sha256"],runtime=runtime,
                weights={k:dict(sha256=WEIGHTS[k],bytes=weight_files[k].stat().st_size) for k in WEIGHTS},
                tokenizer={k:dict(sha256=TOKENIZER[k],bytes=ids_files[k].stat().st_size) for k in TOKENIZER},
                prompt_tokens={k:v.index(49407)-1 for k,v in ids.items()},
                tokenizer_metrics=metrics,total_matrix_mac=spec["total_matrix_mac"],total_unet_calls=spec["total_unet_calls"],
                inference_capabilities=host,inference_executed=False,quality="unverified")
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("project",type=Path)
    p.add_argument("--nex",type=Path,default=HOST)
    for name in ("weights","tokenizer"):p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args();signal.signal(signal.SIGTERM,vision.interrupted)
    try:emit("probe",**probe(a.project,a.nex,a.weights,a.tokenizer))
    except KeyboardInterrupt:emit("interrupted");return 130
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError,subprocess.SubprocessError) as exc:emit("error",detail=str(exc));return 1
    return 0
if __name__=="__main__":sys.exit(main())
