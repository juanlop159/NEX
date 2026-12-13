# Vision 2× RGB reconstruction

This opt-in experiment trains and applies small spatial filters in hosted NEX.
It predicts detail inside each pixel of a supplied RGB image. The mean of
each reconstructed 2×2 block is exactly its original RGB8 pixel, in each
channel. A PNG round trip through the matching box reducer restores every
input byte. Original high-frequency detail is generally not recoverable.
The method neither predicts motion nor synthesizes new frames.

## One image

Start in this checkout after `sh build.sh`. Use the binary for your machine.
Set TRAIN to a trusted, licensed 512×512 RGB8 training PNG and INPUT to a
different 256×192 RGB8 PNG. Use absolute paths. Replace the dimensions
below with your own. The low-level commands use fixed filenames and may
replace their own outputs, so use fresh directories.

~~~sh
SRC="$PWD"
EXE="$SRC/bin/nex-darwin-arm64"
JOB="$(mktemp -d)"
cd "$JOB"
cp "$TRAIN" train.png
cp "$INPUT" frame.png
"$EXE" run "$SRC/tools/vision_detail_train.nex" -1 512 512 32768
"$EXE" run "$SRC/tools/vision_detail_train.nex" 0 512 512 32768
"$EXE" run "$SRC/tools/vision_detail.nex" -1 256 192 1
"$EXE" run "$SRC/tools/vision_detail.nex" 0 256 192 1
~~~

For a standalone starter model in a separate empty directory you can
replace the training image and both training commands with these two calls.

~~~sh
"$EXE" run "$SRC/tools/vision_detail_study.nex" -1
"$EXE" run "$SRC/tools/vision_detail_study.nex" 0
~~~

This builds a 256×256 RGB8 chart of 64 synthetic patches with ramps,
ridges, gratings and smooth windows. It writes `train.png` and fits
`detail.json` using 16,384 samples. No network access or downloads.

Both tools print a JSON event. Mode -1 checks numeric arguments without
opening any data files. Mode 0 performs the work. Training arguments are
mode, width, height and samples. Dimensions must be even, 8 to 512, with
16 to width × height / 4 samples. The canonical output is `detail.json`.
Rendering arguments are mode, width, height and adaptive (1 for local
filters or 0 for the pooled control). Input sides are 1–512, output sides
2–1024. The result is `detail.png`. Use opaque RGB8 only. The underlying
host reader composites transparency over black. No pretrained model is
required. Keep model files private when derived from private images.

## Sequences and interruption

Use a source directory FRAMES containing consecutive RGB8 PNGs named
`frame_000.png` through at most `frame_999.png`. All must be the same
size. Python 3.10+ on macOS or Linux orchestrates a single NEX process
at a time. Each process sees one input and the same frozen weights.

~~~sh
python3 -B "$SRC/tools/vision_detail_sequence.py" --nex "$EXE" \
  --model "$JOB/detail.json" --source "$FRAMES" --out "$JOB/up" --limit 1
python3 -B "$SRC/tools/vision_detail_sequence.py" --nex "$EXE" \
  --model "$JOB/detail.json" --source "$FRAMES" --out "$JOB/up" --resume
~~~

The first command stops after one published frame. The driver records
SHA-256 of the ordered inputs, checkpoint, executable and NEX sources.
It publishes complete files with exclusive hard links and a receipt per
frame on a local filesystem. Resume validates the committed prefix. If
interrupted after PNG publication and before the receipt, it regenerates
that frame and requires byte equality. Changed inputs, edited receipts,
output gaps and conflicting files stop the job. Keep the input and source
directories unchanged throughout. The receipts address process interruption
and accidental changes. They do not authenticate files or guarantee power
loss durability. A killed process can leave temporary files in the job.
Frame timing, audio and video encoding remain separate.

## Model and scope

1. Create paired samples from one image by averaging 2×2 RGB blocks with
   half-up rounding. Stratify in raster order with seed 17 and cycle color
   channels. Use the same spatial coefficients for all three channels.
2. Predict horizontal, vertical and diagonal Haar detail from opposite
   neighbors along the axes, diagonal pairs and the two-pixel axes.
   Odd differences predict horizontal and vertical detail. Even second
   differences predict diagonal contrast. Clamp coordinates at the edges.
3. Solve regularized linear systems for a global filter and five local
   filters. The local choice uses differences of R + 2G + B. Shrink local
   estimates toward the pooled fit. Store 108 signed coefficients in Q12.
4. Apply an integer transform, shrink contrast near gamut limits, and give
   remaining units to the largest fractional parts with stable raster ties.
   Fully saturated channels must stay flat to preserve their input means.

The degradation model is a 2×2 box. Compression, undersampling, sensor
blur or differently filtered inputs can change the ranking. Fixed weights
provide no temporal guarantee. Measure flicker and detail separately.

## Reproduce

~~~sh
cd "$SRC"
python3 -B tests/vision_detail_check.py "$EXE"
python3 -B tests/vision_detail_sequence_check.py "$EXE"
python3 -B tests/vision_detail_benchmark.py "$EXE"
~~~

The first two tests use only Python's standard library and NEX. They check
exact coefficients against rational regression, two hosted routes, edges,
clipping, refusal behavior, SIGTERM recovery and unchanged committed frames.
The optional benchmark also uses FFmpeg. It trains on the center crop of
plate 004 and reports the other eight 256×160 crops individually. To test
all nine, pass `--model /path/to/detail.json` trained on unrelated material.
It reports RGB8 MSE against the crop for bicubic, Lanczos and both NEX modes.
The matched baseline also projects the resized blocks onto the supplied
pixel means with gamut limits and deterministic rounding. No benchmark
winner is assumed or required. Record the FFmpeg version with results.

To evaluate the starter separately on a second, disjoint crop of every
plate, use the model from the study directory and run the following command.

~~~sh
python3 -B tests/vision_detail_benchmark.py "$EXE" --model "$STUDY/detail.json" --corner
~~~

This samples at x=128 and y=96. Keep the same weights across all plates.
Fitting to a single unrepresentative crop can be worse than interpolation.
Evaluate on target footage before adopting a checkpoint.
