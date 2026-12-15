# Portable Vision inference candidate

The #126 Linux audit found that the portable default host could tokenize
but not render: seven optional Vision primitives were absent. The
Creator capability handshake now distinguishes assets/tokenizer from
inference availability before creating output. The original accelerated
Darwin ARM64 backend remains available, with unchanged graph and math.
This separate opt-in host adds the same seven primitives on Linux x86-64
and macOS ARM64 using pure Go, without CGO, BLAS or a network service.
It is an engineering bridge, not completion of NEX-only self-hosting.

    sh build_vision_portable.sh
    EXE="$PWD/bin/nex-vision-portable-linux-amd64"
    python3 -B tests/vision_capabilities_check.py "$EXE" --available yes
    go test -tags nexvisionportable ./cmd/nex -run TestVision
    go test -race -tags nexvisionportable ./cmd/nex -run TestVisionPortable

On macOS use the darwin-arm64 filename. To check the unmodified default
host, use sh build.sh and tests/vision_capabilities_check.py with
--available no. On Apple Silicon also run the original build_vision.sh
and tagged tests; its C/Accelerate backend retains its SIGURG guard.
The portable matrix kernel uses independent row ownership, at most
eight workers, original ascending inner-axis accumulation, and 64
column tiles for nontransposed projections. It supports interleaved
head strides without copying a matrix. This is deterministic per
backend; no cross-backend bitwise equivalence or speed is promised
for arbitrary non-dyadic values. Common shape/work caps remain.

F16/F32 panels retain their previous backend path. BF16 panels now
decode exactly through their FP32 bit pattern, including subnormals and
signed zero; NaN/Inf are refused before conversion. This is a prerequisite
for modern checkpoints, NOT a complete FLUX or Wan architecture.

## Real-weight smoke test

    python3 -B tools/creator_alpha_probe.py examples/creator/alpha-smoke.json --nex "$EXE" --weights "$WEIGHTS" --tokenizer "$TOKENIZER"
    python3 -B tools/creator_alpha.py render examples/creator/alpha-smoke.json --nex "$EXE" --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/portable-smoke --max-steps 1
    python3 -B tools/creator_alpha.py render examples/creator/alpha-smoke.json --nex "$EXE" --weights "$WEIGHTS" --tokenizer "$TOKENIZER" --out output/portable-smoke --resume

Smoke means 64x64, two DDIM steps, one seed: a numerical integration
test, not a useful image. Use a fresh folder. Verify the five pinned
assets from VISION.md. Audit mode must be consistent across both
attempts. For the independent numerical oracle, follow VISION.md with
an uninterrupted audit job. Preserve all actual PNGs, times, RSS and
failures. Do not assume a portable full 512x384 gallery is fast.

## Evidence and pending gates

In an isolated local Go harness reproducing the new matrix and format
conversion functions, go test -race passed six strided non-dyadic
matrix controls (transposed/nontransposed, 1/2/8 workers, exact bits
and untouched padding). All 65,536 F16 and 65,536 BF16 patterns were
checked against independent exponent/mantissa decomposition:
63,488 and 65,280 finite patterns respectively, others refused.
This is not a checkout build or a full NEX test. The developer
container cannot resolve github.com. Exact repo builds, shared tests,
default/optional capability tests, real-weight Linux PNG, Apple
Accelerate regression, physical M4, full CI and visual review remain
pending. No main, default, tolerances, goldens or release changes.
