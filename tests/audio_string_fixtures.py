"""Deterministic grid, forcing and tuning fixtures."""
import random
def grid_cases():
    base=dict(string=[650000,400,80000,16,0],source=[0,5,100000],steps=64)
    good=[base,dict(base,source=[1,1,100000]),dict(base,source=[1,15,100000]),
          dict(base,source=[0,1,-100000]),dict(base,string=[650000,400,80000,16,100000])]
    rng=random.Random(291)
    for n in (4,8,16,32,48,60):
        good.append(dict(string=[650000,400,80000,n,rng.randrange(100001)],
            source=[rng.randrange(2),rng.randrange(1,n),rng.randrange(-100000,100001)],steps=32))
    bad=[dict(base,string=x) for x in ([650000,400,80000,3,0],[650000,400,80000,128,0],
          [0,400,80000,16,0],[650000,0,80000,16,0],[650000,400,80000,16,-1],
          [650000,400,80000,16.5,0])]
    bad.extend(dict(base,source=x) for x in ([0,0,1],[1,16,1],[0,5,10000001],[3,5,100]))
    return good,bad

def force_cases():
    base=dict(string=[650000,400,80000,16,1500],source=[2,0,0],steps=64,
              pulses=[[0,12,340000,40],[6,20,670000,-30]])
    good=[base,dict(base,pulses=[]),dict(base,pulses=[[62,2,500000,1]]),
          dict(base,source=[0,3,100000],pulses=[[0,32,500000,100]]),
          dict(base,string=[650000,400,80000,32,0],pulses=[[10,32,510000,100]])]
    bad=[dict(base,pulses=[r]) for r in ([-1,2,500000,1],[0,1,500000,1],[63,2,500000,1],
          [0,2,0,1],[0,2,1000000,1],[0,2,500000,0],[0,2,500000,10001],[0,2,500000,10000])]
    bad.extend([dict(base,pulses=[[0,2,500000,1]]*33),dict(base,source=[2,0,1])])
    return good,bad
