from audio_string_bridge_oracle import trace
from audio_string_test_driver import run_cases
def cases():
    base=dict(string=[650000,400,80000,16,1200],body=[18000,390000,2000],bridge=[750000,2000],
              source=[0,5,100000],body_nm=0,steps=64)
    good=[base,dict(base,bridge=[750000,0]),dict(base,source=[2,0,0],body_nm=100000),
          dict(base,string=[650000,400,80000,16,0],body=[18000,390000,0]),
          dict(base,string=[650000,400,80000,32,100000],bridge=[720000,5000]),
          dict(base,bridge=[370000,1000],source=[1,3,100000])]
    bad=[dict(base,bridge=r) for r in ([0,1000],[1000000,1000],[750000,-1],[750000,1000001],[750000,1.5])]
    bad.extend([dict(base,body=[99,390000,0]),dict(base,body=[18000,8000001,0]),
                dict(base,body_nm=10000001),dict(base,string=[650000,400,80000,60,0],bridge=[750000,1000000])])
    return good,bad
if __name__=="__main__":
    good,bad=cases()
    assert any(abs(v)>0 for v in trace(good[0])[1+17::21])
    assert all(v==0 for v in trace(good[1])[1+17::21])
    run_cases(good,bad,trace,"audio_string_bridge_probe.nex","string-bridge-probe.json")
