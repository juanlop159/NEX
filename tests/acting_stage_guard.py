"""CLI regressions for cached stage illumination and interrupted runs."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]


def main(a):
    n,t,cache=a.night,a.take,a.cache
    first=json.loads((a.preview/'result.json').read_bytes())
    full=json.loads((a.full/'result.json').read_bytes())
    assert first['preview'] and not full['preview'] and not first['reused']
    assert first['request']==full['request'] and first['request']['stage']['version']=='nex-stage/1'
    assert full['reused']==sorted(r['tick'] for r in first['frames'])
    assert len(full['reused'])==len(first['frames'])>0
    for r in first['frames']:
        k=r['tick']
        name=f'frame_{k:03d}.png'
        assert r==full['frames'][k] and (a.preview/name).read_bytes()==(a.full/name).read_bytes()
    before=(cache/'identity.json').read_bytes()
    refused=[]
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'output'
        for opts in (['-ft'],['-fj'],['-ftj','--foco','256,256,360']):
            proc=subprocess.run([ROOT/'plano',n,t,*opts,'--cache',cache,'--foto','0','-o',out],
                                timeout=70,capture_output=True)
            assert proc.returncode==2 and b'different camera or source' in proc.stderr,proc.stderr
            assert not out.exists() and before==(cache/'identity.json').read_bytes()
            refused.append(opts)
    print(json.dumps(dict(reused=full['reused'],refused=refused)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('night','take','cache','preview','full'):
        parser.add_argument(name,type=Path)
    main(parser.parse_args())
