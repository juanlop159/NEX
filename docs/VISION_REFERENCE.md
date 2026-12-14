# Vision 2× with an earlier reference

This optional NEX experiment borrows fine detail from an earlier
high-resolution image of the same shot. It uses the [spatial 2× model](VISION_DETAIL.md)
for every pixel and falls back to that prediction wherever reference use
is disallowed. It needs a reference for the extra detail. It does not
generate motion, recover true unseen textures or predict depth.

For ARM64 without the Go host see [Native Vision](VISION_NATIVE.md).

## Reproduce a single frame

Build the checkout with `sh build.sh` and keep the root path absolute.
Set LOW to a trusted 160×90 opaque RGB8 PNG, KEY to an earlier 320×180
RGB8 PNG, and adjust the dimensions to match your files. The hosted reader
composites transparency over black. Use a new job directory because the
single-frame tools can overwrite their own files and do not publish
multiple files atomically.

~~~sh
SRC="$PWD"
EXE="$SRC/bin/nex-darwin-arm64"
WORK=$(mktemp -d)
cd "$WORK"
"$EXE" run "$SRC/tools/vision_reference.nex" -1 160 90 4 32 0
"$EXE" run "$SRC/tools/vision_detail_study.nex" 0
cp "$LOW" frame.png
cp "$KEY" reference.png
"$EXE" run "$SRC/tools/vision_reference.nex" 0 160 90 4 32 0
~~~

The study builds the spatial model locally from a generated chart.
You can instead copy a compatible `detail.json` into the job. The last
command writes `detail.png` and a grayscale RGB `reuse.png` at input
resolution. A brighter map value means a higher reference weight.
It is a mixing weight, not a probability of correct reconstruction.

| Argument | Meaning |
|---|---|
| mode | −1 checks arguments without reading job files, 0 renders |
| width, height | Each low-resolution side is an integer from 1 to 256 |
| radius | 0 to 6 output pixels each way. Zero tests a stationary reference |
| strength | 0 to 64 in units of 1/64. Zero needs no reference and returns spatial 2× |
| protect | 1 requires a binary RGB8 `protect.png` at input resolution. White keeps the spatial answer, black allows matching |

The JSON event reports an upper bound on patch comparisons in samples,
plus the number of low pixels assigned positive weight, the subset
assigned a nonzero displacement, protected pixels and accepted tiles.
Assignments can leave saturated channels or coincident predictions
unchanged. With strength zero no motion search runs.

## Sequence, cuts and restart

Use a source directory of low frames named `frame_000.png` onward and
a separate guide directory. Frame indices are zero-based. Each reference
is a full image supplied by the caller, associated with the **first**
frame allowed to use it. For causal evaluation supply only images
observed before that frame. The runner cannot verify capture times.
An example for a clip containing at least eight frames follows.

~~~sh
mkdir "$WORK/guides"
cp "$KEY" "$WORK/guides/reference_000.png"
cp "$MASK" "$WORK/guides/protect_002.png"
touch "$WORK/guides/cut_005"
cp "$NEXT_KEY" "$WORK/guides/reference_007.png"
render_clip() {
  python3 -B "$SRC/tools/vision_detail_sequence.py" --nex "$EXE" \
    --source "$FRAMES" --out "$WORK/result" --model "$WORK/detail.json" \
    --guides "$WORK/guides" --radius 4 --strength 32 --stability 32 "$@"
}
render_clip --limit 1
render_clip --resume
~~~

Frames 0–4 can use KEY. Frame 2 also has a protection mask. The empty
cut marker clears history before frame 5. Frames 5 and 6 use only
spatial 2×. Frame 7 switches to NEXT_KEY. A reference replaces the old
one immediately, so never place a cut and a reference at the same index.
Use a separate, stable guide directory with no unrelated visible entries.
Masks apply to a single frame and require an active reference.

Without `--guides`, jobs retain the original spatial schema and behavior.
Guided jobs use `nex-detail-guided/1` and require the adaptive spatial
filter. With guides, the search defaults to radius 4 and cap 64. Use
`--strength 32` to limit borrowing to one half. The manifest hashes all
input and guide files before rendering, including later inputs, to check
job identity. Each render subprocess receives only the current low frame,
the model, the active reference and any current mask. Restart validates
the complete committed prefix and refuses a changed guide, radius or cap.
Per-frame stdout includes reuse counts when a reference is active.
Only output frames and receipts are persisted by the runner.
No rendered frame becomes a new motion-search key automatically.

### Optional causal stabilization

When `--stability N` is positive, a second NEX pass can mix detail
from the preceding verified output at the **same location**. This is
independent of the reference match. The default is 0 (disabled).
The upper bound is 32/64 so that at least half of the current
prediction is retained. The pass runs only when two consecutive
frames share an active reference. Cuts, new keys, the first frame,
and protection on either side of a transition reset this history.
On resume the previous output is checked against its digest again.
The reference and stability strengths are part of job identity.

For each channel the DC value is the 2×2 mean and the AC values are
the four signed differences from that mean. Choose the smallest of
the requested cap, 48 minus four times the maximum absolute DC change,
and 96 minus the maximum absolute AC change. If that is positive, use
it in units of 1/64 to mix the previous detail into the current block
with the same gamut and rounding rules. Otherwise retain the current
block exactly. The event counts eligible blocks, which can include
identical predictions. This is a bounded causal filter. It can blur
a moving texture when its average color hardly changes.

For direct tests `tools/vision_stability.nex` takes mode, low width,
low height, cap 1–32 and current/previous mask flags. Mode −1 reads no
job files. Mode 0 expects compatible 2× reconstructions named
`detail.png` and `previous.png` with exact block means, plus
`protect.png` and/or `previous-mask.png` when flagged. It writes
`stable.png`. Prefer the sequence runner to enforce provenance.

## Motion model and limits

1. Compute reference box means for all integer phases, including shifts
   of one output pixel. Compare R + 2G + B on the odd/odd lattice of each
   8×8 low tile. Protected samples do not vote. Require at least four
   valid votes and at least half of the available tile votes.
2. Rank candidates by rounded mean absolute difference. The upper weight
   in sixty-fourths is the smaller of 64, twice the distance below cost
   48, and eight times the gap to the runner-up. Clamp at zero. Ties
   reject the match. A single valid displacement has no runner-up.
3. Check each pixel in RGB. Reject out-of-bounds and protected blocks.
   Cap the weight by eight times the distance below maximum channel
   difference 12 and apply the requested strength. These heuristics
   cannot distinguish every occlusion or change of shot.
4. Mix the signed detail of the spatial and reference blocks and
   discard the reference mean. Quantize with the existing gamut limiter
   and largest-remainder writer. Every channel of every 2×2 output block
   sums to exactly four times the low byte, including boundaries.

Translation search has no deformation, depth, or optical-flow model.
A wrong high-resolution reference can have exactly the same block means
as the current frame. Mark cuts, protect new content, and measure
temporal error separately. A smaller RGB error need not reduce flicker.

## Checks and controlled scenes

~~~sh
cd "$SRC"
python3 -B tests/vision_detail_check.py "$EXE"
python3 -B tests/vision_detail_sequence_check.py "$EXE"
python3 -B tests/vision_reference_check.py "$EXE"
python3 -B tests/vision_stability_check.py "$EXE"
python3 -B tests/vision_reference_benchmark.py "$EXE"
~~~

The independent test uses the spatial oracle and directly centers four
mixed samples instead of repeating the Haar transform. The benchmark
requires FFmpeg and the nine repository plates. It reports every case
including a deliberately misleading prior whose adjacent columns are
exchanged. No quality thresholds are part of the benchmark.

For a separate procedural source, render **Transit** from NEX. A moon
moves on a circular orbit in the plane of an inclined annulus. The
renderer uses orthographic depth, ring and planet shadows, procedural
cloud bands and optional four-sample antialiasing. The motion example
is independent of the reference filter. Use a fresh directory.

~~~sh
mkdir "$WORK/transit"
cd "$WORK/transit"
i=0
while [ "$i" -lt 48 ]; do
  "$EXE" run "$SRC/examples/creator/transit.nex" "$i" 256 4
  mv transit.png "$(printf 'frame_%03d.png' "$i")"
  i=$((i+1))
done
ffmpeg -nostdin -v error -framerate 24 -i frame_%03d.png \
  -c:v libx264 -crf 13 -pix_fmt yuv420p -movflags +faststart transit.mp4
~~~

The example accepts frames 0–47, width 160–512 in multiples of 16 and
1 or 4 samples per pixel. A 16:9 frame is written to `transit.png`.

To evaluate a new clip against its known frames, run the following in
a checkout containing the rendered Transit sequence above. The output
directory must be new. This test also accepts other contiguous
`frame_NNN.png` sequences with even RGB8 dimensions up to 512 per side.

~~~sh
python3 -B "$SRC/tests/vision_reference_clip.py" "$EXE" \
  --source "$WORK/transit" --start 18 --count 9 --out "$WORK/scored"
~~~

The test reserves frame 18 as the single key. Frames 19–27 are
box-reduced independently. Each isolated NEX render sees only the low
input, the generated chart model and, where applicable, the earlier
key. The originals are retained outside the inference directory.
`measurements.json` includes input and model hashes, per-frame RGB8
MSE and MSE of errors in successive changes. The latter excludes the
jump from the key to the first prediction. Lower is better in both.
There is no assertion about which control wins. All five policies
must preserve exact per-channel block sums. They are spatial-only,
stationary key, motion with full weight, motion with half weight,
and half weight with stabilization 32. Use `--start 31` in a second
fresh directory to reproduce the separate confirmation window.

## Scope of the initial M4 measurements

Using the 488-byte study model, the nine controlled plate translations
had mean RGB8 MSE 140.182 spatial, 143.931 stationary and 10.773 with
search. With a foreground occluder, mean error was 138.606 spatial,
30.506 with search and 25.724 with search and a supplied protection
mask. On the deliberate alias control, error increased from 202.758
spatial to 378.256 with search. Those results concern translated crops,
not independent videos. No default for existing jobs was changed.

A 256×144 Transit test used frame 18 as a reference for frames 19–27.
Full motion reuse improved spatial MSE, but increased temporal error
by 43.66% vs spatial-only. This motivated the separate stabilization
experiment. With parameters frozen, frame 31 served as key for frames
32–40 of the same animation. The reference was excluded from scoring.

| Policy | RGB8 MSE | Adjacent difference MSE |
|---|---:|---:|
| Spatial only | 69.886 | 11.438 |
| Stationary key | 40.597 | 12.973 |
| Motion, 64 | 35.721 | 17.073 |
| Motion, 32 | 46.108 | 11.896 |
| Motion, 32 and stabilization, 32 | 45.463 | 10.368 |

These are disjoint windows of the same procedural scene with an exact
box reduction. They are not a perceptual study or a guarantee about
unseen footage. This benchmark uses a supplied high-resolution key,
which spatial-only reconstruction does not have.
