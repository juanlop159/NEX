# Temporal stability for NEX portraits

This optional local experiment accepts [parallax takes](PARALLAX.md) with
the original actor, foreground-opacity and composed PNGs. The host uses
NumPy and Pillow. It makes no new diffusion calls. Run from the repository
root with a fresh destination.

~~~sh
NEX=bin/nex-darwin-arm64
python3 -B tests/neural_steady_check.py "$NEX"
python3 -B tools/neural/steady.py --take iris/render --blink iris/blink --nex "$NEX" --out iris/smooth
python3 -B tools/neural/steady.py --take sienna/render --nex "$NEX" --out sienna/smooth
~~~

For each original frame, project the clean previous and following samples
into the current view. The NEX transfer curve weights agreement between
these observations. The filter never reads its own previous output.
Correction fades out as the central half-radius face disk becomes
occluded. Pixels with nonzero stored foreground opacity are retained in
the composite. The first and final frames, optional eyelid edits and a
one-tick margin are copied exactly. The clean layer remains the actor
before the eyelid pass. All byte-preservation checks concern the PNGs
before lossy encoding.

For an audit, run the optional Vision observer described in PARALLAX.md
on both sets of plates. With eyelid edits, also save the observations of
the original edited sequence to iris/blink/observations.jsonl. The
reviewer uses the initial feature locations and the known camera
motion. Report the visible MP4 result separately because overlay,
eyelid and codec changes can dominate the measurement.

~~~sh
python3 tools/neural/steady_review.py --take iris/render --blink iris/blink --after iris/smooth --out iris/measurement.json
ffmpeg -nostdin -framerate 16 -i iris/smooth/frame_%03d.png -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags faststart iris/processed.mp4
python3 tests/neural_steady_video.py iris/render iris/original-blink.mp4 iris/processed.mp4
~~~

Encode the original using identical settings and iris/blink/frame_%03d.png.
The MP4 audit uses FFmpeg and ffprobe and checks the full timeline.
For Sienna omit the blink option and use the original render frames.
The study measures short-term texture variation and can reward excessive
smoothing. Always check detail loss, detection count and intentional motion.
