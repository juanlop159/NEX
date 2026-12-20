"""One pinned, weight-free scene for both review and full-length export."""
import hashlib
from pathlib import Path


SCORES={'iria':'cerca@acento,cerca@regreso:65','eli':'cerca@regreso:65'}


def bundled(p):
    root=Path(__file__).resolve().parent/'iria'
    manifest=root/'SHA256SUMS'
    listing=manifest.read_bytes()
    if hashlib.sha256(listing).hexdigest()!='86248fb6aeced557b427541f88fce319aad2f007dce54319d19ae42bf51a9121':
        p.error('changed demo manifest')
    for line in listing.decode().splitlines():
        expected,name=line.split('  ')
        path=root/name
        if (not path.is_file() or path.resolve()!=path or
                hashlib.sha256(path.read_bytes()).hexdigest()!=expected):
            p.error('changed demo file '+name)
    return root
