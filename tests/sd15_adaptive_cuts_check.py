"""Verify real NEX cut-plan dispatch and budget refusal without model I/O."""
import json,pathlib,sys,tempfile
from sd15_adaptive_cuts import AdaptiveCuts,parse_plan,next_target
from sd_cut_schedule_check import expected
ROOT=pathlib.Path(__file__).resolve().parents[1]
def refused(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid plan accepted")
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    exe=pathlib.Path(sys.argv[1]).resolve()
    for n in (8,16):
        for nk in (2,77):
            cuts=AdaptiveCuts(exe,ROOT,n,5,100000000000,4194304,300)
            for start in (0,14,31,32):
                path=cuts.plan(nk,start)
                optimum,work,sizes=expected(n,nk,start,5,100000000000,4194304)
                at=start; count=fields=0
                while at<32:
                    target=next_target(cuts,nk,at,5)
                    assert target==path[at]
                    fields+=sizes[target-1]; count+=1; at=target
                assert (count,fields)==optimum
            denied=AdaptiveCuts(exe,ROOT,n,8,1,4194304,300)
            refused(lambda:denied.plan(nk,0))
    assert next_target(None,0,30,8)==32
    good=dict(schema="nex-sd-cut-plan/1",feasible=1,commits=1,total_mac_upper=12,total_snapshot_values=8,segments=[[32,12,8]])
    assert parse_plan(json.dumps(good),31,1,12,8)=={31:32}
    scientific=json.dumps(dict(good,total_mac_upper=2000000000,segments=[[32,2000000000,8]])).replace("2000000000","2e9")
    assert parse_plan(scientific,31,1,2000000000,8)=={31:32}
    refused(lambda:parse_plan(scientific.replace("2e9","2.0000000001e9"),31,1,3000000000,8))
    for bad in (dict(good,commits=2),dict(good,total_mac_upper=11),
                dict(good,segments=[[32,13,8]]),dict(good,segments=[[31,12,8]]),
                dict(good,segments=[[32.0,12,8]]),dict(good,segments=[[32,12,9]])):
        refused(lambda:parse_plan(json.dumps(bad),31,1,12,8))
    print("PASS adaptive dispatch: 16 original-shape cut plans, four budget refusals, seven malformed plan refusals")
if __name__=="__main__": main()
