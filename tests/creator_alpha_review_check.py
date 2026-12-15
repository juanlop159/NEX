"""Review pages are offline, escaped, deterministic, and preserve old snapshots."""
import pathlib,tempfile
from unittest.mock import patch
from creator_alpha_check import fixture,fake_assets,refused
import vision
from creator_alpha import render
from creator_alpha_review import review,page
from vision_io import sha
def main():
    if not __debug__:raise SystemExit("assertions required")
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);_,raw,spec,a=fixture(d,steps=1,variants=1)
        with fake_assets(),patch.object(vision,"emit"):
            s=render(a,raw,spec)
            first=review(a.out);path=a.out/first["page"];old=path.read_bytes()
            assert sha(old)==first["sha256"] and old.count(b"Image not yet rendered")==2 and b"<img " not in old
            assert review(a.out)==first
            a.resume=True;a.max_steps=32;s=render(a,raw,spec)
            second=review(a.out);body=(a.out/second["page"]).read_bytes()
            assert second["page"]!=first["page"] and path.read_bytes()==old
            assert b'src="image-01/sd15.png"' in body and b'src="image-02/sd15.png"' not in body
            # Renderer remains escaped even for strings rejected by the actual project parser.
            bad=dict(spec,variants=[dict(spec["variants"][0],job=dict(spec["variants"][0]["job"],prompt='<script>alert("x")</script>')),*spec["variants"][1:]])
            safe=page(bad,s);assert b"<script>" not in safe and b"&lt;script&gt;" in safe
            path2=a.out/second["page"];path2.write_bytes(body+b"x");refused(review,a.out)
            path2.write_bytes(body);assert review(a.out)==second
    print("PASS offline review page: local links, escaped text, immutable snapshots and integrity refusal")
if __name__=="__main__":main()
