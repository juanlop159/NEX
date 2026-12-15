"""Weight-free creative project compiler for the existing local Vision backend."""
from vision import plan as vision_plan
from vision_io import canonical,parse,require,sha

PRESETS={
    "smoke": (64,64,2,7.5),
    "draft": (256,256,12,7.5),
    "square": (512,512,24,7.5),
    "portrait": (384,512,24,7.5),
    "landscape": (512,384,24,7.5),
}
KEYS={"schema","prompt","negative","preset","seeds"}
def project(raw):
    require(len(raw)<=8192,"project exceeds 8192 bytes")
    j=parse(raw)
    require(type(j) is dict and set(j)==KEYS and j["schema"]=="nex-creator-alpha/1","invalid project fields")
    require(type(j["preset"]) is str and j["preset"] in PRESETS,"unknown preset")
    seeds=j["seeds"]
    require(type(seeds) is list and 1<=len(seeds)<=4,"provide one to four seeds")
    require(all(type(s) is int and 1<=s<2147483647 for s in seeds),"invalid seed")
    require(len(set(seeds))==len(seeds),"duplicate seeds")
    w,h,steps,guidance=PRESETS[j["preset"]]
    rows=[]
    for i,seed in enumerate(seeds,1):
        job=dict(schema="nex-vision/1",width=w,height=h,steps=steps,guidance=guidance,
                 seed=seed,prompt=j["prompt"],negative=j["negative"])
        payload=canonical(job)+b"\n"
        _,budget=vision_plan(payload)
        rows.append(dict(id=f"image-{i:02}",job=job,job_sha256=sha(payload),budget=budget))
    return dict(schema="nex-creator-alpha-plan/1",project_sha256=sha(raw),preset=j["preset"],
                backend="local-sd15-vision",kind="neural-still",variants=rows,
                total_matrix_mac=sum(r["budget"]["matrix_mac"] for r in rows),
                total_unet_calls=sum(r["budget"]["unet_calls"] for r in rows),
                quality="unverified",token_count="unchecked",purpose="integration-only" if j["preset"]=="smoke" else "creative-experiment")
def job_bytes(row):
    return canonical(row["job"])+b"\n"
