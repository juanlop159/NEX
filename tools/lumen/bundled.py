"""Pinned, weight-free scenes for both review and full-length export."""
import hashlib
from pathlib import Path


SCORES={'iria':'cerca@acento,cerca@regreso:65','eli':'cerca@regreso:65'}


def bundled(p):
    return verified(p,'iria','86248fb6aeced557b427541f88fce319aad2f007dce54319d19ae42bf51a9121')


def verified(p,name,pin):
    root=Path(__file__).resolve().parent/name
    manifest=root/'SHA256SUMS'
    listing=manifest.read_bytes()
    if manifest.resolve()!=manifest or hashlib.sha256(listing).hexdigest()!=pin:
        p.error('changed demo manifest')
    for line in listing.decode().splitlines():
        expected,name=line.split('  ')
        path=root/name
        if (not path.is_file() or path.resolve()!=path or
                hashlib.sha256(path.read_bytes()).hexdigest()!=expected):
            p.error('changed demo file '+name)
    return root


def pier(argv,*,preview):
    import argparse
    from fixation import dialogue,mark_option
    p=argparse.ArgumentParser(allow_abbrev=False,description='Vera and Eli on the pier')
    p.add_argument('--nex')
    p.add_argument('-o','--out',required=True)
    p.add_argument('--lateral',type=int,metavar='1..100',help='use verified side texture')
    eyes=p.add_mutually_exclusive_group()
    mark_option(eyes)
    eyes.add_argument('--contraplano',action='store_true',
                      help='face the partner across the cut with mirrored marks at depth 8')
    if preview:
        p.add_argument('--actor',choices=['vera','eli'],default='vera')
    else:
        p.add_argument('--pause',type=int)
        p.add_argument('--resume',action='store_true')
    args=p.parse_args(argv)
    root=verified(p,'vera','7cb04b243e38ddc63c5e5b48153fdae18f0205c71df88ebd02e01ecd4b5c0c3e')
    job=[str(root/'set'),'--video','--cache',str(root/'cast'),'--pestanas','--out='+args.out]
    if args.nex is not None:
        job.append('--nex='+args.nex)
    if args.lateral is not None:
        job+=['--lateral',str(args.lateral)]
    lead,reply=(SCORES['iria'],SCORES['eli']) if args.fijar is None else dialogue(p,args.fijar)
    if args.contraplano:
        lead,reply='p8/3/0@acento,p8/3/0@regreso:65','p8/-3/0@regreso:65'
    if preview:
        pointed=args.fijar is not None or args.contraplano
        if pointed and args.lateral is not None:
            p.error('use separate previews for --lateral and gaze marks')
        moment='partitura' if pointed else 'lateral'
        return job+[moment,'--actor',args.actor,'--mirada',reply if args.actor=='eli' else lead]
    if args.pause is not None:
        job+=['--pause',str(args.pause)]
    if args.resume:
        job.append('--resume')
    return job+['--mirada',lead,'--respuesta',reply]
