#!/usr/bin/env python3
"""Create an offline, read-only review page for a verified local gallery."""
import argparse,html,sys
from pathlib import Path
from creator_alpha import inspect,manifest
from creator_alpha_plan import project
from vision_io import canonical,emit,exclusive,read,require,publish,sha

def page(spec,status):
    esc=lambda s:html.escape(str(s),quote=True)
    title="NEX Creator — Local review"
    cards=[]
    for row,st in zip(spec["variants"],status["variants"]):
        job=row["job"];name=esc(row["id"])
        if st["status"]=="rendered":
            src=esc(st["image"])
            visual=f'<a href="{src}"><img src="{src}" alt="Rendered variant {name}" width="{job["width"]}" height="{job["height"]}" loading="lazy"></a>'
            links=f'<p><a href="{src}" download>Save PNG</a> · <a href="{name}/result.json">Result record</a></p><code>{esc(st["png_sha256"])}</code>'
        else:
            visual='<div class="empty">Image not yet rendered</div>';links=""
        cards.append(f'<article>{visual}<div class="body"><h2>{name} <span>{esc(st["status"])}</span></h2>'
                     f'<p>{job["width"]} × {job["height"]} · Seed {job["seed"]} · {st["committed"]}/{st["total"]} steps</p>{links}</div></article>')
    prompt=esc(spec["variants"][0]["job"]["prompt"])
    negative=esc(spec["variants"][0]["job"]["negative"])
    return ("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>NEX Creator — Local review</title><style>
:root{color-scheme:dark}*{box-sizing:border-box}body{margin:0;background:#151817;color:#e8e6e0;font:15px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:36px 20px}header{border-bottom:1px solid #444b46;padding:0 0 24px;margin-bottom:24px}
small{color:#a2ad9e;letter-spacing:.11em;text-transform:uppercase}h1{font-size:clamp(24px,5vw,42px);letter-spacing:-.045em;margin:.3em 0}
.prompt{max-width:76ch;color:#dedbd3}.note{color:#a7aaa4}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr));gap:16px}
article{overflow:hidden;border:1px solid #414741;border-radius:12px;background:#202420}img{width:100%;height:auto;display:block}
.empty{aspect-ratio:1;display:grid;place-items:center;background:#252b27;color:#a7aaa4}.body{padding:16px}h2{font-size:16px;margin:0}
span{font-size:12px;font-weight:400;color:#a2ad9e}code{font-size:10px;overflow-wrap:anywhere;color:#a7aaa4}
a{color:#d4dcbf}footer{margin-top:32px;border-top:1px solid #414741;padding-top:16px;color:#a7aaa4}
</style></head><body><main>"""
    +f'<header><small>NEX / CREATOR ALPHA</small><h1>{esc(title)}</h1><p class="prompt">{prompt}</p>'
    +f'<p class="note">Negative: {negative or "(none)"} · {esc(spec["preset"])} preset</p>'
    +'<p class="note">Local SD 1.5 experimental results. Artifact integrity checked; visual quality unverified.</p></header>'
    +'<div class="grid">'+''.join(cards)+'</div><footer>Private offline snapshot · No scripts, network requests or analytics. '
    +f'Project <code>{esc(spec["project_sha256"])}</code></footer></main></body></html>').encode("utf-8")

def review(root):
    with exclusive(root.absolute(),True):
        raw=read(root/"project.json",8192);spec=project(raw);manifest(root,raw,spec,True)
        status=inspect(root,spec);body=page(spec,status)
        name="review-"+sha(body)+".html";path=root/name
        if path.exists() or path.is_symlink():
            require(read(path,len(body))==body,"review snapshot changed")
        else:publish(path,body)
        return dict(schema="nex-creator-alpha-review/1",page=name,sha256=sha(body),
                    gallery_status=status,quality="unverified")

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("gallery",type=Path);a=p.parse_args()
    try:emit("review",**review(a.gallery))
    except (OSError,ValueError,TypeError,KeyError,OverflowError,RecursionError) as exc:emit("error",detail=str(exc));return 1
    return 0
if __name__=="__main__":sys.exit(main())
