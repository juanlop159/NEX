# NEX TODAY

A 40 second film about the language as it is today. The pictures, the sound and the file are all made by NEX:

- `art/video/nex_today.nex` draws 960 frames (800×450, 24 fps) in graphite and writes `resonance.wav`, a stereo score synthesised by the same program: a chord pad per scene, pencil noise that follows how much is being drawn, and a bell at each scene mark.
- `nex movie DIR 24 960 out.avi` joins them into one AVI (MJPEG video, PCM sound). No other tool is involved. `art/video/render.sh out.avi` does both steps.

Six scenes: the title; "refused before it runs" (types, units, enums, with real compiler messages); the roadmap measured from `roadmap.json`; the compiler building itself (real byte counts of `core.json`); packages (a real run of the resolver); and the closing count of lines written in NEX.

Every number on screen is measured when the film renders, not typed in. `python3 tests/film_check.py` renders eleven frames and checks that they are 800×450, that the same frame twice is byte-identical, that no frame repeats or is blank, and that the ink of the first scene grows as it is drawn. A full render takes about 11 minutes on an Apple Silicon Mac.

The film is not a benchmark and claims nothing about speed; it shows what exists.
