from audio_string_oracle import trace
from audio_string_fixtures import grid_cases
from audio_string_test_driver import run_cases
if __name__=="__main__":
    good,bad=grid_cases()
    run_cases(good,bad,trace,"audio_string_grid_probe.nex","string-grid-probe.json")
