from audio_string_bow_oracle import trace
from audio_string_bow_check import cases as bow_cases
from audio_string_test_driver import run_cases
def cases():
    good,bad=bow_cases();base=good[0]
    good=[dict(j,bristle_N_m=[1000,100000,10000000][i%3]) for i,j in enumerate(good)]
    good.extend([dict(base,bristle_N_m=100),dict(base,bristle_N_m=10000000,bow=[[64,100000,1,8000]])])
    bad=[dict(j,bristle_N_m=100000) for j in bad]+[dict(base,bristle_N_m=k) for k in (99,10000001,100.5)]
    return good,bad
if __name__=="__main__":
    good,bad=cases()
    assert all(v==0 for v in trace(good[1],True))
    assert any(v>0 for v in trace(good[-1],True)[1+21::25])
    run_cases(good,bad,lambda j:trace(j,True),"audio_string_bristle_probe.nex","string-bristle-probe.json")
