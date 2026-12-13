"""Independent mask-constrained sampling, endpoint invariants and malformed masks."""
import argparse,json,pathlib,tempfile
from ca_guided_oracle import guided
from ca_render_check import JOB,NAMES
from film_test_io import run,read,write,gray,clear

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);a=ap.parse_args();exe=a.nex.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'ca-scene.json').write_text(json.dumps(JOB))
        p=run(exe,'run','creator_ca_train.nex',d,0,17,16);assert p.returncode==0,p.stderr
        w=sum(json.loads((d/'ca-weights.json').read_text())['weights'],[])
        ref=bytes((x*23+y*17+c*51+f*13)%256 for f in range(3) for y in range(8) for x in range(8) for c in range(3))
        for f in range(3):write(d/f'reference_{f:03}.png',8,8,ref[f*192:(f+1)*192])
        masks=[[0]*192,[1]*192,[int((x+y+f)%3==0) for f in range(3) for y in range(8) for x in range(8)]]
        wants=[guided((3,8,8),w,71,.35,-.45,4,ref,m,JOB['colors']) for m in masks];routes=[]
        assert wants[0]==ref
        for b in ('run','interpret'):
            images=[]
            for mask,want in zip(masks,wants):
                clear(d,NAMES)
                for f in range(3):write(d/f'repair_{f:03}.png',8,8,gray([255*x for x in mask[64*f:64*(f+1)]]))
                p=run(exe,b,'creator_ca_edit.nex',d,-1);assert p.returncode==0 and not any((d/n).exists() for n in NAMES)
                p=run(exe,b,'creator_ca_edit.nex',d,0);assert p.returncode==0,p.stderr
                assert json.loads(p.stdout)==dict(schema='nex-ca-edit/1',selected_pixels=sum(mask),preserved_pixels=192-sum(mask))
                assert b''.join(read(d/n,8,8) for n in NAMES)==want;images.append([(d/n).read_bytes() for n in NAMES])
            routes.append(images);clear(d,NAMES);write(d/'repair_000.png',8,8,gray([127]*64))
            p=run(exe,b,'creator_ca_edit.nex',d,0);assert p.returncode!=0 and not any((d/n).exists() for n in NAMES)
        assert routes[0]==routes[1]
        print('PASS guided flow: all-known/all-selected/mixed independent RGB oracle, 128 retained pixels, 9 exact PNGs, two refusals')
if __name__=='__main__':main()
