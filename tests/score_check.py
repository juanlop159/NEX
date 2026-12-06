#!/usr/bin/env python3
"""Sheet music is checked like a program: a bar that does not add up, a tie to
nothing, a key that does not exist, a meter that cannot be written, are refused
with a message that says where. Needs the 0.0.14 host only for `read`/NEX itself."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEX = os.environ.get("NEX") or str(ROOT / "bin" / ("nex-darwin-arm64" if sys.platform == "darwin" else "nex-linux-amd64"))
DRV = ROOT / "tests" / "score_io.nex"

def run(d, score):
    (d / "score.json").write_text(json.dumps(score))
    return subprocess.run([NEX, "run", str(DRV)], cwd=d, capture_output=True, text=True, env={**os.environ, "NEX_NO_UPDATE": "1"})

def base(measures, **kw):
    s = {"tempo": {"bpm": 100}, "meter": [4, 4], "key": "C major", "parts": [{"name": "melody", "measures": measures}]}
    s.update(kw); return s

GOOD = base(["C4:q D4:q E4:q F4:q", "G4:w"])
BAD = [
    ("bar too long", base(["C4:q D4:q E4:q F4:q G4:q"]), "bar 1 of melody holds 5 quarter notes but 4/4 needs 4 quarter notes"),
    ("bar too short", base(["C4:q D4:q E4:q F4:q", "G4:h"]), "bar 2 of melody holds 2 quarter notes but 4/4 needs 4 quarter notes"),
    ("dotted note overflows", base(["C4:h. D4:h"]), "bar 1 of melody holds 5 quarter notes"),
    ("triplet short by a third", base(["C4:e3 D4:e3 F4:q G4:h"]), "holds 3.666"),
    ("3/4 bar filled as 4/4", base(["C4:q D4:q E4:q F4:q"], meter=[3, 4]), "3/4 needs 3 quarter notes"),
    ("6/8 bar half an eighth over", base(["C4:q D4:q E4:q F4:e"], meter=[6, 8]), "6/8 needs 3 quarter notes"),
    ("tie to a different pitch", base(["C4:h~ D4:h"]), "a tie in bar 1 goes to a different pitch"),
    ("tie to a rest", base(["C4:h~ r:h"]), "a tied note is followed by a rest"),
    ("tie to nothing at the end", base(["C4:w~"]), "tied to nothing"),
    ("unknown key", base(["C4:w"], key="H major"), "music:"),
    ("key with no mode", base(["C4:w"], key="D"), "the key is written like"),
    ("unknown mode for a key signature", base(["C4:w"], key="D blues"), "no key signature for mode"),
    ("meter that cannot be written", base(["C4:w"], meter=[4, 3]), "d one of 1 2 4 8 16"),
    ("bad token", base(["C4 D4 E4 F4"]), "expected PITCH:DURATION"),
    ("bad duration letter", base(["C4:z"]), "unknown duration"),
    ("bad pitch letter", base(["H4:w"]), "bad note"),
    ("no octave", base(["C:w"]), "no octave"),
    ("pitch out of range", base(["C10:w"]), "out of range"),
    ("too many dots", base(["C4:q...  r:w"]), "too many dots"),
    ("bpm out of range", base(["C4:w"], tempo={"bpm": 5}), "bpm must be 20 to 400"),
    ("no parts", base(["C4:w"], parts=[]), "at least one part"),
    ("parts of different length", base(["C4:w"], parts=[{"name": "a", "measures": ["C4:w"]}, {"name": "b", "measures": ["C4:w", "D4:w"]}]), "different lengths"),
    ("pickup as long as a bar", base(["C4:w", "D4:w"], pickup=True), "pickup of melody must be shorter than a bar"),
]

def main():
    d = Path(tempfile.mkdtemp(prefix="score_"))
    try:
        r = run(d, GOOD); assert r.returncode == 0, r.stderr
        # the same three quarter notes are a full bar of 6/8 and a short bar of 4/4
        assert run(d, base(["C4:q D4:q E4:q"], meter=[6, 8])).returncode == 0
        assert run(d, base(["C4:q D4:q E4:q"])).returncode != 0
        assert run(d, base(["C4:q D4:q E4:q"], pickup=True)).returncode == 0     # as a pickup bar it is allowed
        assert r.stdout.strip().splitlines()[-1] == "duration 4.8", r.stdout
        for name, score, msg in BAD:
            r = run(d, score)
            assert r.returncode != 0 and msg in (r.stderr + r.stdout), (name, r.returncode, r.stderr, r.stdout)
        print(f"score check: a well-formed score loads; {len(BAD)} malformed ones are refused with their message")
    finally:
        shutil.rmtree(d, ignore_errors=True)

main()
