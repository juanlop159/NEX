"""Explicit operator-pinned Qwen BF16 files and publisher-verified Klein/VAE."""
from pathlib import Path
from klein_tokenizer import parse,HEX,REV,need,sha,canonical
from vision_io import digest
from klein_checkpoint_audit import audit as klein_audit
from flux2_vae_assets import prepare as vae_audit

SHARDS={f"model-{i:05}-of-00003.safetensors" for i in range(1,4)}

def qwen_manifest(raw):
    need(len(raw)<=16384,"Qwen manifest exceeds limit")
    q=parse(raw)
    need(type(q) is dict and set(q)=={"schema","publisher","revision","files"} and
         q["schema"]=="nex-qwen-bf16-assets/1" and q["publisher"]=="Qwen/Qwen3-4B","invalid BF16 asset manifest")
    need(type(q["revision"]) is str and REV.fullmatch(q["revision"]),"invalid publisher revision")
    need(type(q["files"]) is dict and set(q["files"])==SHARDS,"expected three BF16 shards")
    for name,r in q["files"].items():
        need(type(r) is dict and set(r)=={"bytes","sha256"} and
             type(r["bytes"]) is int and 1<=r["bytes"]<=16*1024**3 and
             type(r["sha256"]) is str and HEX.fullmatch(r["sha256"]),"invalid shard descriptor")
    return q

def stamp(path):
    s=path.stat()
    return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def assets(directory,raw,vae_source):
    q=qwen_manifest(raw);directory=directory.resolve(strict=True)
    names=sorted(SHARDS|{"klein-transformer.safetensors","flux2-decoder.safetensors"})
    paths={name:(directory/name).resolve(strict=True) for name in names}
    source=vae_source.resolve(strict=True)
    need(all(p.is_file() for p in [*paths.values(),source]),"assets must be regular files")
    before={p:stamp(p) for p in [*paths.values(),source]}
    need(len({v[:2] for v in before.values()})==6,"asset files must be distinct")
    for name,rec in q["files"].items():
        p=paths[name];need(before[p][2]==rec["bytes"] and digest(p)==rec["sha256"],"Qwen shard mismatch: "+name)
    klein=klein_audit(paths["klein-transformer.safetensors"])
    vae=vae_audit("verify",source,paths["flux2-decoder.safetensors"])
    require_unchanged(before)
    report=dict(schema="nex-klein-prompt-assets/1",qwen_manifest_sha256=sha(canonical(q)),qwen=q,
                klein=klein,vae=vae,scope="Qwen operator-approved hashes; Klein/VAE publisher-pinned file checks")
    return paths,before,report

def require_unchanged(before):
    for p,s in before.items():need(stamp(p)==s,"asset changed: "+p.name)
