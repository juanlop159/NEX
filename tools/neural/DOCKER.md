# Reproduce the CPU test on Linux ARM64

The generator needs a host with compute and authorized SD 1.5 and
TAESD [assets](README.md#prepare-the-worker). A Docker engine on an
Apple Silicon Mac exercises Linux locally. For an independent result,
use a separate ARM64 host and preserve its receipt. Neither the client
nor its assistant has to run on the inference host.

This example assumes an existing Docker engine, Python 3.12 slim image
for Linux ARM64, and a Go 1.23.x toolchain on the build host. Work from
the repository root. Verify the source revision and build the NEX
executable. On a Linux ARM64 host, use `sh build.sh --scene`. From macOS use the following cross-build for this specific experiment.

```sh
git rev-parse HEAD
CGO_ENABLED=0 GOOS=linux GOARCH=arm64 go build -trimpath -o bin/nex-linux-arm64 ./cmd/nex
```

## Prepare a separate dependency volume once

Only provision packages with the host owner's permission. The dependency
volume used 542 MiB in this experiment, separate from the image and
checkpoints. Skip this step if the environment is already prepared.
The install container sees the dependency list and an empty volume.
No weights or other source files are mounted here.

```sh
VOLUME=$(docker volume create --label nex.surface.deps=1)
printf '%s\n' "$VOLUME"
docker run --rm --pull never --platform linux/arm64 \
  --cap-drop ALL --security-opt no-new-privileges \
  -v "$VOLUME:/deps" \
  -v "$PWD/tools/neural/surface-study/linux-arm64-packages.txt:/packages.txt:ro" \
  python:3.12-slim python -m pip install --target /deps --no-cache-dir \
  --only-binary=:all: --no-compile --disable-pip-version-check -r /packages.txt
```

The recorded package list includes packaging 25.0. Without that module,
safetensors 0.6.2 failed to import in the initial clean environment.
The list records versions. It is not a signed distribution of wheels.

## Run offline

Set VOLUME to the prepared volume name, and NEX_WEIGHTS to the absolute
path of the read-only asset directory on the execution host. Use a fresh
destination per run. The only writable host mount is the output directory.

```sh
test -n "$VOLUME" && test -d "$NEX_WEIGHTS" || exit 1
docker volume inspect "$VOLUME" >/dev/null || exit 1
DEST=$(mktemp -d)
printf '%s\n' "$DEST"
git rev-parse HEAD > "$DEST/commit.txt"
docker run --rm --network none --pull never --platform linux/arm64 \
  --read-only --tmpfs /tmp:rw,size=96m --cap-drop ALL --security-opt no-new-privileges \
  --memory=2600m --memory-swap=2600m --cpus=4 \
  -v "$VOLUME:/deps:ro" -v "$PWD:/nex:ro" -v "$NEX_WEIGHTS:/weights:ro" \
  -v "$DEST:/evidence" -w /nex -e NEX_NO_UPDATE=1 -e NEX_CPU_WEIGHTS=stream \
  -e PYTHONPATH=/deps -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=4 -e MALLOC_ARENA_MAX=2 python:3.12-slim sh -ec '
    NEX=bin/nex-linux-arm64
    uname -sm
    sha256sum "$NEX"
    echo "$NEX_CPU_WEIGHTS" > /evidence/weights-mode.txt
    python tools/neural/probe.py --backend cpu --nex "$NEX" --weights /weights > /evidence/probe.json
    python tests/neural_stream_check.py
    python tests/neural_surface_check.py "$NEX"
    python tests/neural_cpu_check.py /weights
    python tools/neural/worker.py --backend cpu --nex "$NEX" --weights /weights \
      --job tools/neural/jobs/cpu-detail.json --out /evidence/render
    python tools/neural/review.py /evidence/render > /evidence/review.json
    python tools/neural/motion.py --backend cpu --nex "$NEX" --weights /weights \
      --job tools/neural/motions/surface.json --out /evidence/turn
    cat /sys/fs/cgroup/memory.peak > /evidence/peak.txt
    cat /sys/fs/cgroup/memory.events
  ' >"$DEST/worker.log" 2>&1
```

Use cpu-lock.json for the protected image comparison. The archived
experiments used separate processes and fresh containers per job so
peak memory could be attributed. The command above combines tests for
convenience. Memory peaks include file cache. A 2600 MiB limit is an
observed configuration for the stated jobs, not a universal minimum.

The default CPU path prepares all model parameters in FP32. The explicit
stream mode retains file-backed CPU tensors at stored precision and
converts each requested operator to FP32. It trades repeated conversion
for a smaller resident set. No quantization, step cuts or automatic device
switch. The mode is recorded in movie receipts. Keep weights-mode.txt
beside still-image receipts. The old reference checks remain unchanged.

To retire this environment, verify the exact volume name and that no
worker needs it before running `docker volume rm "$VOLUME"`. Keep the
original weights and evidence separate.
