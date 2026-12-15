"""Strict prompt request compiler for the modern reference image route."""
from klein_tokenizer import canonical,parse,sha,need,prompt_text,HEX,REV,MODEL
SCHEMA="nex-klein-prompt/1"
PREPARED="nex-qwen-prepared/1"
QG=[151936,2560,32,8,128,9728,36]
KG=[128,7680,24,128,9216,5,20]
VG=[32,32,512,512,256,128,3]
RNG="nex-park-miller-box-muller-channel-major/1"

def request(raw):
    need(len(raw)<=16384,"request too large")
    q=parse(raw)
    need(type(q) is dict and set(q)=={"schema","prompt","width","height","seed","budget"} and
         q["schema"]==SCHEMA,"invalid image request")
    prompt_text(q["prompt"])
    need(len(canonical(q))+1<=16384,"canonical request exceeds stored byte limit")
    for k in ("width","height"):
        n=q[k];need(type(n) is int and 64<=n<=512 and n%16==0,"reference dimensions must be 64..512 in multiples of 16")
    need(type(q["seed"]) is int and 1<=q["seed"]<=2147483646,"invalid seed")
    b=q["budget"]
    need(type(b) is dict and set(b)=={"wall_seconds","max_png_bytes"},"invalid budget")
    need(type(b["wall_seconds"]) is int and 1<=b["wall_seconds"]<=3600,"invalid wall budget")
    need(type(b["max_png_bytes"]) is int and 1024<=b["max_png_bytes"]<=2097152,"invalid PNG budget")
    return q

def prepared(raw,q):
    need(len(raw)<=32768,"prepared token record too large")
    p=parse(raw)
    keys={"schema","ids","valid","template_sha256","prompt_sha256","asset_manifest_sha256",
          "publisher","revision","transformers_version","tokenizers_version","inference_executed","scope"}
    need(type(p) is dict and set(p)==keys and p["schema"]==PREPARED and p["publisher"]==MODEL and
         p["inference_executed"] is False,"invalid prepared token record")
    for name in ("template_sha256","prompt_sha256","asset_manifest_sha256"):
        need(type(p[name]) is str and HEX.fullmatch(p[name]),"invalid preparation digest")
    need(type(p["revision"]) is str and REV.fullmatch(p["revision"]),"invalid tokenizer revision")
    need(p["prompt_sha256"]==sha(q["prompt"].encode("utf-8")),"tokens refer to another prompt")
    need(len(canonical(p))+1<=32768,"canonical token record exceeds stored byte limit")
    n=p["valid"];ids=p["ids"]
    need(type(n) is int and 1<=n<=512 and type(ids) is list and len(ids)==512 and
         all(type(i) is int and 0<=i<QG[0] for i in ids),"invalid prepared IDs")
    # Require explicit right padding; verify against the approved tokenizer at preparation.
    if n<512:need(all(i==ids[n] for i in ids[n:]),"nonuniform right padding")
    return p

def compile_job(q,p):
    ph,pw=q["height"]//16,q["width"]//16
    n=ph*pw;tile=min(32,n)
    job=dict(schema="nex-klein-seeded/1",seed=q["seed"],
             qwen=dict(geometry=QG,taps=[9,18,27],opts=[32,64,128,0],ids=p["ids"],valid=p["valid"]),
             klein=dict(geometry=KG,axes=[32,32,32,32],opts=[n,512,tile,64,128,0],steps=4),
             vae=dict(geometry=VG,patch_height=ph,patch_width=pw,opts=[64,64]))
    plan=dict(schema="nex-klein-prompt-plan/1",request_sha256=sha(canonical(q)),
              prepared_sha256=sha(canonical(p)),job_sha256=sha(canonical(job)),
              image=dict(width=q["width"],height=q["height"],packed_tokens=n,context_tokens=512),
              rng=RNG,steps=4,backend="explicit operator choice",
              model="Klein 4B + Qwen3-4B BF16 reference + FLUX.2 VAE",
              budget=q["budget"],inference_executed=False,quality="unverified",
              scope="reference research; no FP8 or publisher RNG parity")
    return job,plan
