# Native RGB input and 2× video reconstruction

The ARM64 VM can run the existing Vision detail, reference, stability
and training programs directly. All image decoding and reconstruction
runs in NEX or NEX-0. Python still manages directories, hashing,
locking and sequence receipts. The Go host can build the initial seed.
Keep the VM and compiler from the same trusted checkout.

## Build on Apple silicon

```sh
set -eu
SRC="$PWD"
WORK="$(mktemp -d)"
sh build.sh
sh bootstrap/bootstrap.sh macos "$WORK/seed"
"$WORK/seed/nexc3" macos "$WORK/nexvm" "$SRC/bootstrap/vm/main.nex"
VM="$WORK/nexvm"
CORE="$SRC/cmd/nex/core.json"
python3 -B tests/vision_native_check.py "$VM" --native-core "$CORE"
python3 -B tests/vision_native_check.py "$SRC/bin/nex-darwin-arm64"
```

The runtime reads opaque 8-bit RGB and straight 8-bit RGBA PNG files
with no interlacing. RGBA is composited on black using the hosted
16-bit rounding convention. PNG filters 0 through 4 and stored, fixed
and dynamic DEFLATE blocks are supported. Chunks are CRC checked and
the zlib Adler-32 must match. The decoder bounds each dimension at
1024, the file at 8 MiB and the DEFLATE block count at 16,384. It uses
the existing file scratch and returns a GC-managed RGB array. No extra
library, external decoder process or model download is required.

Palette images, grayscale, tRNS, interlaced and 16-bit inputs, JPEG
and unsupported critical chunks are outside this decoder. Ancillary
profiles do not trigger color conversion. Network or untrusted inputs
have not been qualified. Use trusted local program and data files.
The VM still writes stored PNG streams. Compare decoded RGB bytes
across engines since their compression and file hashes differ.

## Run a verified sequence

Use the [Vision reference layout](VISION_REFERENCE.md). The sequence
driver accepts opaque RGB8 PNGs only. Set LOW and GUIDES to absolute
directories with at least two frames. Guided inputs are at most
256×256, spatial-only inputs at most 512×512. The reference is 2×
the input on both axes and must come from an earlier frame.

```sh
(
  cd "$WORK"
  "$VM" run "$CORE" "$SRC/tools/vision_detail_study.nex" 0
)
run_clip() {
  python3 -B "$SRC/tools/vision_detail_sequence.py" --nex "$VM" \
    --native-core "$CORE" --source "$LOW" --guides "$GUIDES" \
    --strength 32 --stability 32 --model "$WORK/detail.json" \
    --out "$WORK/result" "$@"
}
run_clip --limit 1
run_clip --resume
```

The optional `--native-core` adds the compiler SHA-256 to the job
identity alongside the VM, input frames, source files, model and
guides. Changing engines or compilers requires a new output folder.
Existing hosted invocations and their manifest format are unchanged.

## Verification

`tests/vision_native_check.py` runs in the three IMAGE paths and
checks generated PNGs, channel arithmetic, malformed input, masks,
motion and temporal stabilization against independent calculations.
On direct ARM64 it also exercises a native sequence with a pause,
a changed compiler refusal and a cut. Emulated runners still execute
the image and motion checks. The four original hosted Vision tests
run in the separate process phase. Historical golden membership is
unchanged. The remaining STUDIO primitives require the hosted runtime.

For the complete IMAGE report run from a clean checkout with a built
host and a new destination outside the tree.

```sh
python3 -Bu tests/image_qa.py --build-native --require-clean --report "$WORK/image.json"
```
