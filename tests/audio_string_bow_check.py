from audio_string_bow_oracle import trace
from audio_string_test_driver import run_cases
def cases():
    base=dict(string=[650000,400,80000,16,1500],source=[2,0,0],position=340000,steps=64,
              bow=[[32,100000,1000,8000],[32,-100000,1000,8000]])
    good=[base,dict(base,bow=[[64,100000,0,8000]]),dict(base,bow=[[64,1000,50000,20000]]),
          dict(base,bow=[[64,0,1000,8000]],source=[0,5,100000]),
          dict(base,string=[650000,400,80000,32,0],position=260000),
          dict(base,bow=[[16,100000,1000,8000],[16,0,0,8000],[32,-100000,2000,5000]])]
    bad=[dict(base,position=x) for x in (0,1000000,340000.5)]
    bad.extend(dict(base,bow=x) for x in ([],[[63,0,0,0]],[[65,0,0,0]],[[64,5000001,0,0]],[[64,0,-1,0]],[[64,0,1,20001]]))
    return good,bad
if __name__=="__main__":
    good,bad=cases()
    assert any(v==1 for v in trace(good[2])[19::24])
    assert all(v==0 for i,v in enumerate(trace(good[1])[1:]) if i%24!=22)
    run_cases(good,bad,trace,"audio_string_bow_probe.nex","string-bow-probe.json")
