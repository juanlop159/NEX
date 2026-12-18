"""Contract tests for face protection, latent weights and bounded pose search."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from nexvm_native import png_pixels

HERE = Path(__file__).resolve().parents[1]/'tools/neural'
sys.path.insert(0,str(HERE))
from worker import parse_job
from pose import open_hand, search


def main():
    if not __debug__:
        raise SystemExit('enable assertions')
    assert open_hand({'hands':[]},512,512)['flags']==['expected-one-hand']
    assert open_hand({'hands':[{},{}]},512,512)['detected']==2
    assert open_hand({'hands':[{}]},512,512)['flags']==['uncertain-joints']
    job = json.loads((HERE/'jobs/open.json').read_text())
    for rects in ([[0,0,0,10]], [[-1,0,2,1]], [[0,0,513,1]], [[True,2,1,1]],
                  [[0,0,1,1]]*9, [1], None):
        try:
            parse_job(dict(job,protect=rects))
        except ValueError:
            continue
        raise AssertionError(rects)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        def run(mode):
            return subprocess.check_output([str(Path(sys.argv[1]).resolve()),'run',
                str(HERE/'detail.nex'),str(mode),'256','192','24','48','128','17','0.5'],
                cwd=d,timeout=45,env=dict(os.environ,NEX_NO_UPDATE='1'))
        (d/'canvas.rgb').write_bytes(bytes([10])*256*192*3)
        (d/'patch.rgb').write_bytes(bytes([250])*256*256*3)
        locks = [[60,40,32,64],[75,88,26,48]]
        (d/'locks.json').write_text(json.dumps(locks))
        mask = np.fromstring(run(2).strip()[1:-1],sep=' ').reshape(32,32)
        y,x = np.indices((32,32))*4+1.5
        distances = [np.maximum.reduce([left-(x+24),x+24-left-w+1,
                                        top-(y+48),y+48-top-h+1]) for left,top,w,h in locks]
        t = np.clip(np.minimum.reduce(distances)/12,0,1)
        np.testing.assert_allclose(mask,t*t*(3-2*t),rtol=0,atol=1e-14)
        run(3)
        w,h,rgb = png_pixels((d/'detail.png').read_bytes())
        actual = np.frombuffer(rgb,dtype=np.uint8).reshape(h,w,3)
        for left,top,width,height in locks:
            assert np.all(actual[top:top+height,left:left+width] == 10)
        assert np.all(actual[110,119] == 250)
        assert np.all(actual[110,105] > 10) and np.all(actual[110,105] < 250)
        assert np.all(actual[:48] == 10)
        history = []
        def fake_render(j,folder):
            history.append(j['seed'])
        def measure(*args):
            return dict(flags=[] if history[-1]==2 else ['uncertain-joints'])
        report = search(job,[1,2,3],d/'early',fake_render,measure)
        assert history==[1,2] and report['decision']=='review'
        report = search(job,[7,8],d/'none',fake_render,measure)
        assert history==[1,2,7,8] and report['decision']=='no-match'
    print('PASS overlapping locks, 1024 latent weights, invalid boxes, stop and exhaustion')


if __name__=='__main__':
    main()
