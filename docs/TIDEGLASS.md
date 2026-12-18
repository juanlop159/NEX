# Tideglass

Generate a 64-frame procedural loop and its stereo score in NEX. The
Python driver handles scheduling, hashing and receipts. It needs Python
3.10+ on a POSIX machine. The example uses trusted local sources, no
model weights and no web service.

```sh
sh build.sh
EXE="$PWD/bin/nex-darwin-arm64"
JOB="$(mktemp -d)/tide"
render_tideglass() {
  python3 -B tools/tideglass.py --nex "$EXE" --width 384 --out "$JOB" "$@"
}
render_tideglass --plan
render_tideglass --limit 1
render_tideglass --resume
ffmpeg -v error -framerate 24 -i "$JOB/frame_%03d.png" -i "$JOB/tideglass.wav" \
  -c:v libx264 -pix_fmt yuv420p -crf 12 -c:a aac -b:a 192k \
  -movie_timescale 48000 -movflags +faststart "$JOB/tideglass.mp4"
```

On Linux x86-64 use bin/nex-linux-amd64. To run without the Go host
use the [native build](VISION_NATIVE.md) with a fresh job and pass
`--nex "$VM" --native-core "$CORE"`. FFmpeg is only needed for MP4.
Use widths 96 through 1024 divisible by 16 and 1 or 4 samples per pixel.
The last line on success is JSON with event paused or complete. A plan
prints the job including input hashes and creates no files. Keep each
job in its own directory. On resume the driver checks prior files
against their SHA-256 receipts and refuses changed inputs or gaps.
Receipts detect accidental changes. They do not authenticate writers.

For one still, from a new folder, run the absolute executable with
`run /path/to/examples/creator/tideglass.nex 0 512 4`. The direct
programs write fixed filenames. Frame 64 repeats 0 for testing. Omit it
from exports. The soundtrack has 2,000 sample frames per video frame at
48 kHz, with pitched strikes at frames 4, 28 and 44 and a periodic bed.

The reusable ray function in lib/glass_sphere.nex takes an exterior
unit ray and a homogeneous sphere in air. It computes the reflected
and transmitted directions and one internal bounce. The scene uses
unpolarized Fresnel weights, path-length absorption and a moving lens.
The sky, wave normals, horizon and underwater glow are art directed.
There is no fluid simulation or full light transport. The scene is
programmed and does not depend on a text generation model.

Run `python3 -B tests/tideglass_check.py "$EXE" --vm "$VM"` to compare
decoded frames and PCM at 96×54 using the two local engines. This also
checks closure, changed input, damaged output, pause and resume. The VM
argument is optional for host-only verification.
