"""Read-only original-model inventory. Presence/size checks are NOT a hash audit."""
import argparse
import json
import os
from pathlib import Path
import stat
import sys

def inspect_files(files):
    rows=[];seen={}
    for name,(path,expected) in sorted(files.items()):
        row=dict(name=name,expected_bytes=expected,actual_bytes=None,state="missing")
        try:
            s=path.stat()
        except FileNotFoundError:
            pass
        except OSError as exc:
            row.update(state="unreadable",detail=type(exc).__name__)
        else:
            row["actual_bytes"]=s.st_size
            if not stat.S_ISREG(s.st_mode):row["state"]="not-regular"
            elif (s.st_dev,s.st_ino) in seen:row.update(state="alias",alias_of=seen[(s.st_dev,s.st_ino)])
            else:
                seen[(s.st_dev,s.st_ino)]=name
                row["state"]="wrong-size" if (expected is not None and s.st_size!=expected) or s.st_size==0 else "present"
        rows.append(row)
    return dict(files=rows,all_present_and_known_sizes_match=all(r["state"]=="present" for r in rows),
                known_expected_bytes=sum(r["expected_bytes"] or 0 for r in rows),
                known_missing_or_wrong_bytes=sum(r["expected_bytes"] or 0 for r in rows if r["state"]!="present"),
                unbounded_files=[r["name"] for r in rows if r["expected_bytes"] is None],
                hash_audit_performed=False,inference_executed=False)

def inventory(weights,manifest,vae_source,packed=False):
    from klein_prompt_assets import qwen_manifest
    from klein_checkpoint_audit import PUBLISHED_BYTES
    from flux2_vae_assets import SIZE
    from klein_stage_packed import SIDECARS
    q=qwen_manifest(manifest)
    files={name:(weights/name,r["bytes"]) for name,r in q["files"].items()}
    files.update({"klein-transformer.safetensors":(weights/"klein-transformer.safetensors",PUBLISHED_BYTES),
                  "flux2-decoder.safetensors":(weights/"flux2-decoder.safetensors",None),
                  "vae-original":(vae_source,SIZE)})
    if packed:files.update({name:(weights/name,None) for name in SIDECARS})
    result=inspect_files(files)
    try:
        s=os.statvfs(weights)
        free=s.f_bavail*s.f_frsize
    except OSError:free=None
    return dict(schema="nex-klein-asset-inventory/1",revision=q["revision"],packed=packed,
                available_weight_filesystem_bytes=free,**result,
                scope="metadata only; complete publisher hash/descriptor audit still required")

def main():
    from vision_io import read
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--qwen-manifest",type=Path,required=True)
    p.add_argument("--vae-source",type=Path,required=True)
    p.add_argument("--packed-weights",action="store_true");a=p.parse_args()
    try:
        r=inventory(a.weights,read(a.qwen_manifest,16384),a.vae_source,a.packed_weights)
        print(json.dumps(r,sort_keys=True,allow_nan=False))
        return 0 if r["all_present_and_known_sizes_match"] else 1
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:p.exit(1,str(exc)+"\n")
if __name__=="__main__":sys.exit(main())
