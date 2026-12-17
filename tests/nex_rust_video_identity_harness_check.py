"""Host-only self-test of benchmark fixture/oracle and acceptance boundary."""
import json
from copy import deepcopy
from nex_rust_video_identity_benchmark import SHAPES,expected,validate_payload

def main():
    if not __debug__:raise SystemExit("assertions required")
    total=0
    for f,k in (*SHAPES,(64,32)):
        for mode in (0,1):
            for repeats in (1,4):
                want=expected(f,k,repeats,mode)
                row=dict(schema="nex-video-identity-bench/1",**want)
                assert all(v==0 for v in validate_payload(json.dumps(row),want).values())
                assert len(want["grad"])==f*192
                total+=len(want["grad"])+8
    want=expected(7,8,4,0);row=dict(schema="nex-video-identity-bench/1",**want)
    bad=[]
    for key,value in (("schema","other"),("metrics",[0]),("distinct",float("nan")),("checksum",float("inf")),
                      ("counts",[float(x) for x in want["counts"]]),("grad",[False]*len(want["grad"])),
                      ("checksum",want["checksum"]+1)):
        r=deepcopy(row);r[key]=value;bad.append(json.dumps(r))
    r=deepcopy(row);del r["distinct"];bad.append(json.dumps(r))
    r=deepcopy(row);r["grad"][0]+=1;bad.append(json.dumps(r))
    r=deepcopy(row);r["counts"][0]+=1;bad.append(json.dumps(r))
    bad.append(json.dumps(row)[:-1]+',"schema":"nex-video-identity-bench/1"}')
    bad.append(json.dumps(row)+"\n{}")
    for raw in bad:
        try:validate_payload(raw,want)
        except (AssertionError,ValueError):pass
        else:raise AssertionError("malformed payload accepted")
    print("PASS host benchmark harness:",16,"fixtures,",total,"scalar fields,",len(bad),"refusals")
if __name__=="__main__":main()
