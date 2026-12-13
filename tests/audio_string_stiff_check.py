from audio_string_stiff_oracle import trace
from audio_string_test_driver import run_cases
def cases():
    base=dict(string=[650000,400,80000,16,0],rigidity_nano_Nm2=100000,source=[1,3,100000],mode=3,steps=64)
    good=[base,dict(base,rigidity_nano_Nm2=0),dict(base,rigidity_nano_Nm2=10000000),
          dict(base,source=[0,5,100000],string=[650000,400,80000,32,100000]),
          dict(base,source=[1,15,100000],mode=15),
          dict(base,source=[2,0,0],string=[650000,400,80000,48,1500])]
    bad=[dict(base,rigidity_nano_Nm2=v) for v in (-1,100000001,100.5)]
    bad.extend([dict(base,mode=16),dict(base,string=[650000,400,80000,60,0],rigidity_nano_Nm2=100000000)])
    return good,bad
if __name__=="__main__":
    good,bad=cases()
    assert trace(good[0])[0]>trace(good[1])[0]
    run_cases(good,bad,trace,"audio_string_stiff_probe.nex","string-stiff-probe.json")
