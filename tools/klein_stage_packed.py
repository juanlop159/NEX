"""Bind verified, immutable feature-major sidecars to a stage asset report."""
from pathlib import Path

SIDECARS=("klein-double-io.safetensors","klein-single-io.safetensors")

def augment(directory,base,verify,stamp,unchanged):
    paths,before,report=base
    root=Path(directory).resolve(strict=True)
    extra={name:(root/name).resolve(strict=True) for name in SIDECARS}
    if any(not path.is_file() for path in extra.values()):
        raise ValueError("sidecar must be a regular file")
    stamps={path:stamp(path) for path in extra.values()}
    if len({v[:2] for v in [*before.values(),*stamps.values()]})!=len(before)+len(SIDECARS):
        raise ValueError("sidecars must be distinct from original assets and each other")
    combined={**before,**stamps}
    unchanged(combined)
    proof=verify("verify",paths["klein-transformer.safetensors"],*(extra[n] for n in SIDECARS))
    if proof["checkpoint"]!=report["klein"] or len(proof["sidecars"])!=2:
        raise ValueError("packed checkpoint identity differs")
    if any(p.get("verified") is not True or p.get("source_sha256")!=report["klein"]["sha256"] for p in proof["sidecars"]):
        raise ValueError("unverified sidecar or source identity differs")
    unchanged(combined)
    for name,path in extra.items():
        if (root/name).resolve(strict=True)!=path:
            raise ValueError("sidecar path changed during audit")
    return {**paths,**extra},combined,{**report,"packed":proof}
