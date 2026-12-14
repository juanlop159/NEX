"""Exercise every offline scoring domain and refusal independently of the learner."""
import argparse,json,pathlib,tempfile
from film_test_io import run,write,gray,depth
from material_online_eval_oracle import compare

def main():
    if not __debug__:raise SystemExit('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('nex',type=pathlib.Path);ap.add_argument('--route',choices=('run','interpret'));a=ap.parse_args()
    exe=a.nex.resolve(strict=True);w=h=2;t=2;area=w*h;n=area*t
    j=dict(schema='nex-mesh-transfer/1',width=w,height=h,frames=t,exposure=1,ids=[1]*n,faces=[1]*n,chart=[0]*(3*n),curves=[0]*(9*n))
    candidate=[20,30,40]*n;truth=[100,110,120]*n
    eligible=[1,1,1,1,0,1,1,1]
    br=[6,4,6,3,0,6,2,1];orr=[6,6,3,4,0,6,6,1]
    base=candidate[:];online=candidate[:]
    for i in range(n):
        if br[i]==6:base[3*i:3*i+3]=[90,105,125]
        if orr[i]==6:online[3*i:3*i+3]=[101,109,120]
    expected=compare(candidate,base,online,truth,eligible,br,orr,area,t)
    assert [expected[k] for k in range(0,20,4)]==[7,2,2,1,2]
    routes=[]
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);(d/'mesh-transfer.json').write_text(json.dumps(j));report=d/'online-chart-eval.json'
        def emit(prefix,values,packed=False):
            for f in range(t):
                lo,hi=f*area,(f+1)*area
                write(d/f'{prefix}{f:03}.png',w,h,depth(values[lo:hi]) if packed else values[3*lo:3*hi])
        for prefix,values in (('candidate_',candidate),('truth_',truth),('chart-frame_',base),('online-frame_',online)):emit(prefix,values)
        emit('chart-reason_',br,True);emit('online-reason_',orr,True)
        for f in range(t):write(d/f'eligible_{f:03}.png',w,h,gray([255*v for v in eligible[f*area:(f+1)*area]]))
        for route in ((a.route,) if a.route else ('run','interpret')):
            report.unlink(missing_ok=True)
            q=run(exe,route,'creator_material_online_eval.nex',d,-1);assert q.returncode==0 and not report.exists(),q.stderr
            q=run(exe,route,'creator_material_online_eval.nex',d,0);assert q.returncode==0,q.stderr
            frozen=report.read_bytes();assert json.loads(frozen)==dict(schema='nex-material-online-eval/1',frames=t,metrics=expected)
            for invalid in ([9]+orr[1:],orr[:4]+[6]+orr[5:],[0]+orr[1:]):
                emit('online-reason_',invalid,True)
                q=run(exe,route,'creator_material_online_eval.nex',d,0);assert q.returncode!=0 and report.read_bytes()==frozen
            emit('online-reason_',orr,True)
            corrupt=online[:];corrupt[3*2]=99;emit('online-frame_',corrupt)
            q=run(exe,route,'creator_material_online_eval.nex',d,0);assert q.returncode!=0 and report.read_bytes()==frozen
            emit('online-frame_',online)
            routes.append(frozen)
        if not a.route:assert routes[0]==routes[1]
    print('PASS online evaluator: five matched domains, exact integer SSE, four refusals per route')
if __name__=='__main__':main()
