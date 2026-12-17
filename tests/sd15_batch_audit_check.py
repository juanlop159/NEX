"""No-weight independent audit grammar regression."""
import json
from sd15_batch_audit import parse_batch_audit,evaluated_indices

def main():
    for pan,hold,expected in (([0,1],None,[0,1]),([0,-1],None,[0,1]),
                              ([0,0],None,[0]),([1,2],0,[0]),([0,2],None,[0,1,2])):
        job=dict(frames=3,pan=pan,reuse_identical=1)
        if hold is not None: job["hold_frame"]=hold
        assert evaluated_indices(job)==expected
    for reuse in (0,1):
        for crop in (False,True):
            job=dict(frames=3,kv_across_frames=reuse)
            if crop: job.update(pan=[0,1],reuse_identical=1)
            expected=[0,1] if crop else [0,1,2]
            manifest=dict(evaluated_frames=len(expected),unet_calls=2,sequence_unet_calls=2*len(expected))
            if reuse: manifest.update(planned_kv_pairs=16,planned_extra_avoided_kv_pairs=16*(len(expected)-1))
            lines=["NEX-BATCH-AUDIT/1"]
            for i in range(3):
                ran=int(i in expected); prior=16 if reuse and ran and i>0 else 0
                lines.append(f"FRAME {i} {ran} {prior} {16*ran}")
            total=16*(len(expected)-1) if reuse else 0
            lines.extend([f"TOTAL {len(expected)} {total}",json.dumps(manifest)])
            out=parse_batch_audit("\n".join(lines),job,manifest,16)
            assert out["extra_avoided_kv_pairs"]==total
            assert out["evaluated_frames"]==len(expected)
            for i,value in ((0,"BAD"),(1,"FRAME 0 1 1 16"),(2,"FRAME 0 1 0 16"),
                            (2,"FRAME 1 1 0 33"),(-2,"TOTAL 3 -1"),(-1,"{}")):
                bad=lines.copy(); bad[i]=value
                try: parse_batch_audit("\n".join(bad),job,manifest,16)
                except (AssertionError,ValueError,KeyError): pass
                else: raise AssertionError("bad audit accepted")
    print("PASS batch audit: 5 crop plans, 4 valid ledgers, 24 invalid records")
if __name__=="__main__": main()
