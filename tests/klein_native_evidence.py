"""Export only completed synthetic parity cases; no production quality claim."""
from pathlib import Path
import re
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from vision_io import canonical,check_image,identity,publish,require,save,sha
from klein_stage_codec import HEADER,spec,validate_spec

ENTRIES=["tools/creator_klein_seeded.nex","tools/creator_klein_stage.nex",
         "tools/klein_stage_codec.py","tools/pack_feature_major.py","tools/feature_major_bytes.py",
         "tests/klein_native_evidence.py","tests/klein_staged_native_check.py",
         "tests/klein_seeded_check.py","tests/qwen_klein_vae_check.py","tests/qwen_klein_bridge_check.py",
         "tests/qwen_context_check.py","tests/qwen_context_oracle.py",
         "tests/modern_klein_velocity_check.py","tests/modern_klein_schedule_check.py",
         "tests/modern_flow_oracle.py","tests/modern_flow_check.py",
         "tests/flux2_vae_check.py","tests/flux2_vae_oracle.py","tools/flux2_vae_assets.py",
         "tools/klein_checkpoint_audit.py","tools/klein_packed_assets.py",
         "tests/klein_stage_codec_check.py"]

def check_receipt(receipt,shape):
    count=validate_spec(shape)
    require(type(receipt) is dict and set(receipt)=={"kind","bytes","sha256","shape"} and
            receipt["kind"]=="f64" and receipt["shape"]==list(shape) and
            type(receipt["bytes"]) is int and receipt["bytes"]==HEADER.size+8*count and
            type(receipt["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}",receipt["sha256"]),
            "invalid tensor receipt")

def export(root,exe,route,backend,selector,job,weights,context_receipt,latent_receipts,png,png_reference,errors):
    require(route in ("run","interpret") and type(backend) is int and backend in (0,1,2),"invalid test route")
    require(type(selector) is int and 0<=selector<=30 and selector%2==0,"synthetic selector required")
    width=16*job["vae"]["patch_width"];height=16*job["vae"]["patch_height"]
    require(png==png_reference,"PNG does not match monolithic reference")
    digest=check_image(png,dict(width=width,height=height))
    require(len(latent_receipts)==job["klein"]["steps"]==len(errors)-1,"incomplete numerical evidence")
    require(all(type(e) in (int,float) and 0<=e<=1e-10 for e in errors),"invalid numerical error")
    check_receipt(context_receipt,spec(job,0,bool(selector&8)))
    for stage,receipt in enumerate(latent_receipts,1):check_receipt(receipt,spec(job,stage))
    report=dict(schema="nex-klein-native-fixture-evidence/1",scope="synthetic untrained weights; not learned image quality",
                route=route,backend=backend,selector=selector,job_sha256=sha(canonical(job)),
                runtime=identity(exe,ENTRIES),weights={k:sha(v) for k,v in sorted(weights.items())},
                context=context_receipt,latents=latent_receipts,max_abs_error=max(errors),
                image=dict(width=width,height=height,sha256=digest,bytes=len(png),name="fixture.png"),
                checks=dict(monolithic_png_equal=True,independent_context_and_latents=True,independent_rgb8_equal=True,original_assets_unchanged=True))
    require(root.is_dir() and not root.is_symlink(),"invalid evidence root")
    dest=root/f"{route}-backend-{backend}-selector-{selector}"
    dest.mkdir(mode=0o700,exist_ok=False)
    publish(dest/"fixture.png",png)
    save(dest/"job.json",job)
    # Manifest is written last: readers must require it before accepting a case.
    save(dest/"evidence.json",report)
    return dest
