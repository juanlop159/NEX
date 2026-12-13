from audio_string_hammer_oracle import trace
from audio_string_test_driver import run_cases
def cases():
    base=dict(string=[650000,400,80000,16,1500],source=[2,0,0],
              hammer=[340000,5000,1000000000,0,500000],hammer_initial=[-10000,500000],steps=64)
    good=[base,dict(base,hammer_initial=[-10000,-500000]),dict(base,hammer_initial=[0,0]),
          dict(base,hammer=[340000,5000,1000000000,0,0],string=[650000,400,80000,16,0]),
          dict(base,hammer=[340000,5000,1000000000,100000,500000]),
          dict(base,string=[650000,400,80000,32,100000],hammer=[260000,2000,100000000,0,1000000])]
    bad=[dict(base,hammer=x) for x in ([0,5000,1000000000,0,0],[340000,99,1000000000,0,0],
        [340000,5000,999999,0,0],[340000,5000,10000000001,0,0],[340000,5000,1000000000,-1,0],
        [340000,5000,1000000000,0,-1],[340000,5000,1000000000,0,100000001])]
    bad.extend([dict(base,hammer_initial=[10000,500000]),dict(base,hammer_initial=[0,5000001])])
    return good,bad
if __name__=="__main__":
    good,bad=cases();width=22
    assert any(v>0 for v in trace(good[0])[1+18::width])
    assert all(v==0 for v in trace(good[1])[1+18::width])
    assert all(v==0 for v in trace(good[2]))
    assert all(v==0 for v in trace(good[3])[1+21::width])
    run_cases(good,bad,trace,"audio_string_hammer_probe.nex","string-hammer-probe.json")
