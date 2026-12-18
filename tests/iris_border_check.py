"""Measure texture loss from clamped displacement in the contracted iris."""
from pathlib import Path
import sys
from film_test_io import read

if len(sys.argv)<2:
    sys.exit("Supply at least one rendered frame")

for name in sys.argv[1:]:
    rgb = read(Path(name),320,180)
    for rows in (range(6), range(173,179)):
        differences = [abs(rgb[y*960+x]-rgb[(y+1)*960+x])
                       for y in rows for x in range(390,570)]
        variation = sum(differences)/len(differences)
        print(name, rows.start, variation)
        assert variation > 1.5, "contracted frame lost vertical texture"
