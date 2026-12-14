"""Wide 768-dimensional feature adapter with an analytic ridge solution.
No CLIP weights are used; this tests the dimensional path only."""
import argparse,json,pathlib,tempfile
from film_test_io import run
from neural_caption_adapter_oracle import predict,evaluate

def near(a,b,eps=1e-9):
    assert len(a)==len(b)
    for x,y in zip(a,b):
        if isinstance(x,list):near(x,y,eps)
        else:assert abs(x-y)<eps,(x,y)
def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);d0=768
    meta=dict(id='wide-feature-control',cfg=[49408,77,12,64,3072,12,128],merge_count=48894,sizes=[1,1,1])
    def vec(a=0,b=0,c=0):return [a,b,c]+[0.]*(d0-3)
    def dataset(x,y):return dict(schema='nex-caption-features/1',encoder=meta,rows=len(x),features=[v for row in x for v in row],conditions_q1000=y)
    train=dataset([vec(1),vec(-1),vec(b=1),vec(b=-1)],[500,0,-500,0,0,250,0,-250])
    held=dataset([vec(.6,.8),vec(c=1),vec(1)],[300,200,0,0,500,0])
    routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);tr=d/'caption-training-features.json';ho=d/'caption-heldout-features.json'
        ck=d/'caption-adapter.json';report=d/'caption-adapter-heldout.json'
        tr.write_text(json.dumps(train));ho.write_text(json.dumps(held))
        for route in ((a.route,) if a.route else ('run','interpret')):
            q=run(exe,route,'creator_caption_adapter_train.nex',d,0,10000);assert q.returncode==0,q.stderr
            raw=ck.read_bytes();m=json.loads(raw)
            assert m['rows']==4 and m['encoder']==meta and m['anchors']==train['features']
            near(m['weights'],[1/2.04]+[0.]*(d0-1)+[0.,.5/2.04]+[0.]*(d0-2))
            near(m['bias'],[0,0]);near(m['mean_labels'],[0,0])
            q=run(exe,route,'creator_caption_adapter_eval.nex',d,0,1,1000);assert q.returncode==0,q.stderr
            eraw=report.read_bytes();r=json.loads(eraw);summary,rows=evaluate(m,held,1)
            near(r['summary'],summary);near(r['rows'],rows);assert [v[0] for v in rows]==[1,2,1]
            assert summary[3]==2 and summary[6]==1 and summary[5]<summary[4]
            # Range refusal is separate from distance refusal.
            invalid=dict(m,weights=m['weights'][:]);invalid['weights'][0]=2
            ck.write_text(json.dumps(invalid))
            q=run(exe,route,'creator_caption_adapter_eval.nex',d,0,1,1000);assert q.returncode==0,q.stderr
            r=json.loads(report.read_bytes());summary,rows=evaluate(invalid,held,1)
            near(r['summary'],summary);near(r['rows'],rows);assert [v[0] for v in rows]==[3,2,3]
            refusal=report.read_bytes();ck.write_bytes(raw)
            bad=json.loads(json.dumps(held));bad['features'][0]=10;ho.write_text(json.dumps(bad))
            q=run(exe,route,'creator_caption_adapter_eval.nex',d,0,1,1000)
            assert q.returncode!=0 and report.read_bytes()==refusal
            ho.write_text(json.dumps(held));routes.append((raw,eraw,refusal))
            print(route,'768 dimensions, analytic dual ridge, matched coverage and range refusal',flush=True)
        if not a.route:assert routes[0]==routes[1]
    print('PASS wide caption adapter: exact analytic coefficients, distance/range refusal and invalid feature control')
if __name__=='__main__':main()
