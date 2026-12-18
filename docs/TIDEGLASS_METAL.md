# Tideglass on Metal

Experimental macOS 15+ preview for the pinned [NEX scene](TIDEGLASS.md).
The Python emitter uses literal rewrites on two SHA-256 locked source
files only. The camera, sampling and atmosphere extensions live in Metal.
This is a scene-specific experiment. General NEX programs still use the
existing compiler. Run only trusted shaders. No models or downloads.

From the repository root, use a complete 384x216 one-sample host job
from the linked instructions as JOB. Use Python without -O. Run in
Bash or zsh on a Metal-capable Mac with a recent SDK.

```sh
set -eo pipefail
D=$(mktemp -d)
python3 -B tools/tideglass_metal/emit.py > "$D/tide.metal"
clang -Wall -Werror -O2 -fobjc-arc -framework Foundation -framework Metal \
  tools/tideglass_metal/render.m -o "$D/tide"
/usr/bin/time -l "$D/tide" "$D/tide.metal" 384 0 65 1 > "$D/base.raw" 2> "$D/base.log"
python3 -B tests/tideglass_metal_check.py "$JOB" "$D/base.raw" > "$D/comparison.json"
/usr/bin/time -l "$D/tide" "$D/tide.metal" 1920 0 64 4 2> "$D/hd.log" |
  ffmpeg -v error -f rawvideo -pixel_format rgba -video_size 1920x1080 -framerate 24 \
  -i - -i "$JOB/tideglass.wav" -c:v libx264 -pix_fmt yuv420p -crf 13 \
  -movie_timescale 48000 -c:a aac -b:a 192k -movflags +faststart "$D/clip.mp4"
"$D/tide" "$D/tide.metal" 3840 0 1 4 |
  ffmpeg -v error -f rawvideo -pixel_format rgba -video_size 3840x2160 -i - -frames:v 1 "$D/still.png"
```

Arguments after the shader are width (96..3840 multiple of 16), first
frame, count (within 0..64 inclusive) and grid. Stdout is packed RGBA8
16:9, stderr records device and per-frame GPU seconds. The runner reuses
one shared output buffer. Frame 64 is a seam check only. Restart from
any frame with the first/count arguments. The caller owns file integrity.

Grid 1 uses float32 and safe math. The star threshold is evaluated
offline in binary64 because the sine hash amplifies rounding. Each
384-wide preview frame must have mean absolute channel error below 0.05
and MSE below 1 on the 8-bit scale. The frame 64 repeat is exact.
These preview checks are independent of the unchanged host/VM tests.

Grid 4 integrates 16 stratified space/time samples over a half-frame
shutter, with separate red, green and blue refractive indices and a
periodic noise cloud field instead of the original bands and stars.
This is an artistic approximation. No measured spectral data or exact
CPU oracle for this variant.

## Apple M4 observations

Reference host job from #162 at 7130f79. Across 64 frames at 384x216,
MAE 0.002984, PSNR 64.88 dB, 33,971 differing channel values, maximum
126. Localized large errors remain. The 65 dispatches including the
repeat took 0.00685 GPU seconds. Grid 4 at 1920x1080 took 3.208 GPU
seconds for 64 frames, 3.44 s renderer wall including pipe backpressure,
22,265,856 bytes renderer peak RSS. This excludes encoder RSS, encoder
flush and prior NEX audio generation. Device times exclude compilation.
These are single observations with possible cache reuse. No end-to-end
speed ratio or real-time guarantee. Generic SSA lowering, isolated
compile costs and cross-device precision remain open.
