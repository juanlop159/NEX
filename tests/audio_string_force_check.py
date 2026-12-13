from audio_string_oracle import trace
from audio_string_fixtures import force_cases
from audio_string_test_driver import run_cases
if __name__=="__main__":
    good,bad=force_cases()
    run_cases(good,bad,lambda j:trace(j,True),"audio_string_force_probe.nex","string-force-probe.json")
