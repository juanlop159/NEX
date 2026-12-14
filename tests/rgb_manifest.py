"""Portable RGB8 PNG manifest: distinguish file bytes from decoded pixels."""
import argparse,hashlib,json,pathlib,struct
from film_test_io import read

def manifest(paths):
    records=[];names=set();digest=hashlib.sha256()
    for p in sorted(paths,key=lambda p:p.name):
        assert p.name not in names, 'duplicate basename';names.add(p.name)
        raw=p.read_bytes();assert raw[:8]==b'\x89PNG\r\n\x1a\n' and raw[12:16]==b'IHDR'
        w,h=struct.unpack_from('>II',raw,16);assert 0<w<=16384 and 0<h<=16384 and w*h<=16777216
        rgb=read(p,w,h);name=p.name.encode('utf-8');digest.update(struct.pack('>III',len(name),w,h));digest.update(name);digest.update(rgb)
        records.append(dict(name=p.name,width=w,height=h,png_sha256=hashlib.sha256(raw).hexdigest(),rgb24_sha256=hashlib.sha256(rgb).hexdigest()))
    return dict(schema='nex-rgb-manifest/1',ordered_raster_sha256=digest.hexdigest(),files=records)

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('png',type=pathlib.Path,nargs='+');a=ap.parse_args();print(json.dumps(manifest(a.png),indent=2,sort_keys=True))
if __name__=='__main__':main()
