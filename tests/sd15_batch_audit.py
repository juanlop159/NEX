"""Independent validation of batch audit records against a fixed transition job."""
import json
import math

def evaluated_indices(job):
    frames=job["frames"]
    assert type(frames) is int and 2<=frames<=120
    if not job.get("reuse_identical",0):
        return list(range(frames))
    pan=job["pan"]
    assert len(pan)==2
    def coord(i,d):
        i=job.get("hold_frame",i)
        return (1 if d>=0 else -1)*((2*abs(d)*i+frames-1)//(2*(frames-1)))
    coords=[tuple(coord(i,d) for d in pan) for i in range(frames)]
    return [i for i in range(frames) if i==0 or coords[i]!=coords[i-1]]

def parse_batch_audit(stdout,job,manifest,expected_pairs=None):
    lines=stdout.splitlines()
    frames=job["frames"]
    assert len(lines)==frames+3 and lines[0]=="NEX-BATCH-AUDIT/1"
    assert json.loads(lines[-1])==manifest
    evaluated=evaluated_indices(job)
    reuse=job.get("kv_across_frames",0)==1
    if reuse:
        pairs=manifest["planned_kv_pairs"]
        assert type(pairs) is int and 0<=pairs<=32
        if expected_pairs is not None: assert pairs==expected_pairs
    else:
        pairs=expected_pairs
    previous=0; total=0; ledger=[]
    for i,line in enumerate(lines[1:-2]):
        tag,*fields=line.split()
        assert tag=="FRAME" and len(fields)==4
        index,ran,prior,filled=map(int,fields)
        assert index==i and ran==int(i in evaluated)
        if ran:
            assert 0<=filled<=32
            if pairs is None: pairs=filled
            assert filled==pairs and prior==(filled if reuse and previous else 0)
            previous+=1
        else:
            assert prior==filled==0
        total+=prior
        ledger.append(dict(frame=i,evaluated=bool(ran),prior_pairs=prior,filled_pairs=filled))
    tag,n,hits=lines[-2].split()
    assert tag=="TOTAL" and int(n)==previous==len(evaluated) and int(hits)==total
    assert manifest.get("evaluated_frames",frames)==previous
    assert manifest["sequence_unet_calls"]==previous*manifest["unet_calls"]
    assert total==(pairs*(previous-1) if reuse else 0)
    if reuse: assert total==manifest["planned_extra_avoided_kv_pairs"]
    return dict(evaluated_frames=previous,retained_pairs_per_frame=pairs,
                extra_avoided_kv_pairs=total,frames=ledger)
