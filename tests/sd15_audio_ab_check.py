"""Offline benchmark accounting regression, without claiming a timed run."""
from copy import deepcopy
from sd15_audio_ab import summarize

def main():
    if not __debug__: raise SystemExit("assertions required")
    records=[dict(pair=0,side="reference",seconds=2,wav_sha256="a"*64),
             dict(pair=0,side="candidate",seconds=1,wav_sha256="a"*64),
             dict(pair=1,side="candidate",seconds=1.5,wav_sha256="a"*64),
             dict(pair=1,side="reference",seconds=3,wav_sha256="a"*64)]
    assert summarize(records,2)==dict(reference_median_seconds=2.5,candidate_median_seconds=1.25,
                                      reference_over_candidate=2,wav_sha256="a"*64,pairs=2)
    def refuse(r,pairs=2):
        try: summarize(r,pairs)
        except (AssertionError,ValueError,KeyError): return
        raise AssertionError("invalid A/B ledger accepted")
    for i,key,value in ((0,"pair",False),(0,"seconds",True),(0,"seconds",float("nan")),
                        (1,"seconds",0),(2,"side","reference"),(3,"pair",0),
                        (1,"wav_sha256","b"*64),(1,"wav_sha256","G"*64),
                        (1,"wav_sha256","+"+"a"*63)):
        bad=deepcopy(records); bad[i][key]=value; refuse(bad)
    refuse(records[:-1]); refuse(records,True)
    print("PASS audio A/B accounting: one matched ledger, eleven refusals")
if __name__=="__main__": main()
