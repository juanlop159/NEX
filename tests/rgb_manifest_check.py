"""Different PNG encodings with equal RGB must have equal raster manifests."""
import pathlib,tempfile,struct,zlib
from film_test_io import chunk,write
from rgb_manifest import manifest

def main():
    if not __debug__:raise SystemExit('assertions required')
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);a=root/'a';b=root/'b';a.mkdir();b.mkdir();rgb=bytes(range(18));p=a/'frame_000.png';q=b/p.name;write(p,3,2,rgb)
        raw=b'\0'+rgb[:9]+b'\0'+rgb[9:];payload=zlib.compress(raw,0);head=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',3,2,8,2,0,0,0));q.write_bytes(head+chunk(b'IDAT',payload[:5])+chunk(b'IDAT',payload[5:])+chunk(b'IEND',b''))
        m,n=manifest([p]),manifest([q]);assert m['ordered_raster_sha256']==n['ordered_raster_sha256'] and m['files'][0]['rgb24_sha256']==n['files'][0]['rgb24_sha256'] and m['files'][0]['png_sha256']!=n['files'][0]['png_sha256']
        write(q,3,2,bytes([255])+rgb[1:]);assert manifest([q])['ordered_raster_sha256']!=m['ordered_raster_sha256']
        try:manifest([p,q]);raise RuntimeError('duplicate accepted')
        except AssertionError:pass
    print('PASS RGB manifest: encoding independence, pixel sensitivity and duplicate-name refusal')
if __name__=='__main__':main()
