"""Compare one fresh text solve against a resumed and retimed bank, on one host."""
import argparse
import json
from pathlib import Path
import tempfile

from neural_faceta_session import sha
from neural_vigia_replay import source


def verify(exe,full,replayed,resumed,prefix):
    bank=full/'take'
    with tempfile.TemporaryDirectory() as work:
        proof=source(bank,exe,prefix,Path(work))
        assert source(resumed,exe,prefix,Path(work))==proof and proof['zoomed']
    a,b=[json.loads((p/'bank.json').read_bytes()) for p in (bank,resumed)]
    assert (a['unet'],b['unet'])==(70,54) and not a['reused'] and b['reused']
    for key in ('camera','actor','eye','specs','files','nex','sources','backend'):
        assert a[key]==b[key],key
    for name,h in a['files'].items():
        assert sha(bank/name)==h==sha(resumed/name),name
    for left,right in zip(a['scene']['trace'],b['scene']['trace']):
        for key in ('step','context','projection','raw','state'):
            assert left[key]==right[key],key
    result=dict(prefix=proof,unet=[70,54,0],files=len(a['files']),traces=len(a['scene']['trace']))
    for p,n in ((full,70),(replayed,0)):
        audit=json.loads((p/'audit.json').read_bytes())['take']
        assert audit['bank_checked'] and audit['reported_unet']==n
        take=json.loads((p/'take/take.json').read_bytes())
        assert take['bank']==sha((bank if p==full else resumed)/'bank.json')
    for stage in ('take','night'):
        x,y=full/stage,replayed/stage
        for i in range(80):
            f=f'frame_{i:03}.png'
            assert sha(x/f)==sha(y/f),(stage,i)
        assert sha(x/'mix.wav')==sha(y/'mix.wav')
        result[stage]=dict(frames=80,wav=sha(x/'mix.wav'),
                           movie_identical=sha(x/'film.mp4')==sha(y/'film.mp4'))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('nex','full','replayed','resumed','prefix'):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    print(json.dumps(verify(*(v.resolve() for v in vars(a).values())),allow_nan=False))
