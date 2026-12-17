"""Host-only tests of timing validation and four-route orchestration."""
import json
from unittest.mock import patch
from nex_rust_video_identity_benchmark import expected
from nex_video_identity_resident import NAMES,validate,compare

def main():
    if not __debug__:raise SystemExit("assertions required")
    want=expected(7,8,8,0)
    def payload(seconds):return json.dumps(dict(schema="nex-video-identity-bench/1",**want,objective_seconds=seconds))
    assert validate(payload(.25),want,1.)[0]==.25
    invalid=[payload(x) for x in (0,-1,True,"0.2",float("nan"),float("inf"),1.01)]
    invalid.append(payload(.1)[:-1]+',"objective_seconds":0.2}')
    invalid.append(json.dumps(dict(schema="nex-video-identity-bench/1",**want)))
    for raw in invalid:
        try:validate(raw,want,1.)
        except (AssertionError,ValueError):pass
        else:raise AssertionError("invalid timing accepted")
    calls=[]
    commands={name:[name] for name in NAMES}
    def fake(cmd,work):
        calls.append(cmd[0])
        return 1.,payload((NAMES.index(cmd[0])+1)/8)
    with patch("nex_video_identity_resident.run",side_effect=fake):
        report=compare(commands,want,None,3,8)
    assert len(calls)==16 and calls[:4]==list(NAMES)
    assert all(calls[i:i+4].count(n)==1 for i in range(0,16,4) for n in NAMES)
    assert report["nex_pairwise_over_moments"]==.5
    assert report["rust_pairwise_over_moments"]==.75
    assert report["nex_over_rust_pairwise"]==1/3
    assert report["nex_over_rust_moments"]==.5
    assert report["median_seconds_per_call"]["nex_pairwise"]==1/64
    for at in (1,4,5,16):
        calls.clear()
        def bad(cmd,work):
            dt,raw=fake(cmd,work)
            if len(calls)==at:
                row=json.loads(raw);row["checksum"]+=1;raw=json.dumps(row)
            return dt,raw
        with patch("nex_video_identity_resident.run",side_effect=bad):
            try:compare(commands,want,None,3,8)
            except AssertionError:pass
            else:raise AssertionError("incorrect objective accepted")
        assert len(calls)==at
    print("PASS resident harness: 9 invalid timing refusals, 4 invalid objective refusals, 16 calls and exact ratios")
if __name__=="__main__":main()
