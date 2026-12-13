# Vision temporal refinement on bounded RGB8 clips

This optional hosted experiment uses the two convolution layers in
[the original denoiser](SPATIOTEMPORAL_EVIDENCE.md). It refines supplied
frames. The tiny synthetic model processes R, G and B independently.
It cannot generate missing motion, align moving objects or infer cuts.
No external weights or model service are needed.

## Run in a fresh directory

Start in the source checkout after `sh build.sh`. Set EXE to the actual
absolute executable on your platform. Supply eight trusted RGB8 PNGs named
`noisy_000.png` through `noisy_007.png`, each 96 by 54, in the directory
held in INPUT. Each render writes `frame_000.png` onward. Use a new
directory per output because existing output files may be overwritten.

~~~sh
SRC="$PWD"
EXE="$SRC/bin/nex-darwin-arm64"
python3 -B tests/vision_temporal_tiles_check.py "$EXE"
JOB="$(mktemp -d)"
mkdir "$JOB/model" "$JOB/mean"
cp "$INPUT"/noisy_00[0-7].png "$JOB/model/"
cp "$INPUT"/noisy_00[0-7].png "$JOB/mean/"
cd "$JOB/model"
"$EXE" run "$SRC/tools/vision_temporal_tiles.nex" -1 8 54 96 1000 4 0
"$EXE" run "$SRC/tools/creator_st_train.nex" 0 17 256
"$EXE" run "$SRC/tools/vision_temporal_tiles.nex" 0 8 54 96 1000 4 0
cd "$JOB/mean"
"$EXE" run "$SRC/tools/vision_temporal_mean.nex" 0 8 54 96 4
~~~

The learned tool takes seven integer arguments in this order.

| Argument | Contract |
| --- | --- |
| MODE | -1 validates dimensions and flags only, without file I/O. 0 loads the checkpoint and all inputs before rendering. |
| T | 1–10 frames |
| H, W | 2–128 each, at most 65,536 total pixels across the clip |
| BLEND | 0 passes input bytes through, 1000 applies full residual refinement |
| CUT | 0 for a continuous shot, otherwise the zero-based first frame of shot two, strictly below T |
| MASKED | 0 selects everything. 1 loads a binary RGB8 repair_NNN.png per frame, black to protect and white to select. |

The mean control accepts MODE, T, H, W and CUT. It rounds the same-pixel
mean of each available previous, current and next frame within one shot.
It loads no weights. Compare both approaches with a clean aligned target.
The mean can outperform this small network with a still camera and can
leave trails when objects move.

## Boundaries and verification

Each 4×7×7 core reads up to two extra samples in each direction, the
receptive radius of the two consecutive one-hop convolutions. Clip real
boundaries before building the grid, including both sides of a cut. Every
network call stays within an 8×11×11 block (968 pixels), below the original
1,024-pixel limit. A neighbor outside a mask still supplies input context.
Only selected core pixels are written into the result. Empty cores skip
the network. The CLI returns pixel and tile counts, including the actual
number of expanded RGB positions evaluated. The complete input, mask and
output remain resident. This implementation does not stream a long movie.

The regression compares every output byte against the untiled direct
coordinate reference per shot. It includes a 10×16×17 volume, partial
tiles, a single selected voxel, empty masks, exact zero blend, altered
future frames on both sides of a cut control, two hosted routes, and
invalid inputs. The halo argument applies to this specific local network.
Global attention requires a different algorithm.
