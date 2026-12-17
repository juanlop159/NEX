"""Host-only contract checks of runtime attribution; no native timing claims."""
from unittest.mock import patch
import json
from nex_rust_video_identity_benchmark import expected
from nex_video_runtime_attribution import paired

def main():
    if not __debug__:raise SystemExit("assertions required")
    want=expected(7,8,1,0)
    raw=json.dumps(dict(schema="nex-video-identity-bench/1",**want))
    names=("source_full","source_lean","bytecode_full","bytecode_lean","rust")
    commands={n:[n] for n in names}
    calls=[]
    def fake(cmd,work):
        name=cmd[0];calls.append(name)
        return float(names.index(name)+1),raw
    with patch("nex_video_runtime_attribution.run",side_effect=fake):
        report=paired(commands,want,None,3)
    assert len(calls)==20 and calls[:5]==list(names)
    assert all(calls[i:i+5].count(n)==1 for i in range(0,20,5) for n in names)
    assert all(len(v)==3 for v in report["seconds"].values())
    assert report["medians"]==dict(zip(names,(1.,2.,3.,4.,5.)))
    assert report["source_over_cached"]==1/3
    assert report["full_over_lean_source"]==1/2
    assert report["cached_lean_over_rust"]==4/5
    assert all(v==0 for errors in report["max_abs_error"].values() for v in errors.values())
    for fail_at in (1,5,6,20):
        calls.clear()
        def bad(cmd,work):
            dt,data=fake(cmd,work)
            if len(calls)==fail_at:
                row=json.loads(data);row["checksum"]+=1;data=json.dumps(row)
            return dt,data
        with patch("nex_video_runtime_attribution.run",side_effect=bad):
            try:paired(commands,want,None,3)
            except AssertionError:pass
            else:raise AssertionError("invalid payload accepted")
        assert len(calls)==fail_at
    print("PASS attribution harness: five routes, three samples each, four invalid-payload refusals")
if __name__=="__main__":main()
