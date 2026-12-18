# Portable creator preview

Build a fresh directory with Go 1.23.x from the repository root.
The kit includes two CPU Linux binaries, a WASI Preview 1 module, a Node
runner, the NEX libraries, four examples, STUDIO documentation and notices.

```sh
D=$(mktemp -d)
sh tools/portable/build.sh "$D/kit"
(cd "$D" && zip -qr nex.zip kit)
# Optional, Linux with Python 3 and Node with WASI. Test after packaging.
python3 tests/portable_check.py "$D/kit"
```

See [agent instructions](../tools/portable/START.md). The normal updater
is excluded with the nexoffline build tag. Neither CLI is a sandbox.
Use trusted source in an isolated execution environment. Hosting and
execution quotas belong to the provider. This research kit is unsigned,
separate from releases and independent of Metal. NEX source defines the
scene. A text-only assistant can write source but needs an execution
tool to return pixels. The included scenes do not perform model inference.

## Iris acceptance study

[An example visual brief](../tools/portable/START.md) maps to editable
NEX functions in lib/iris.nex and a launcher. The agent interprets
the request. Only the declared controls are accepted by the launcher.
A common seed preserves fibers. Motion samples a padded texture using a
radial displacement. A screen-space reflection and stereo chord share
the light phase. This is an artistic macro study.

After the build above, in a fresh test kit, run on Linux and then WASI.

```sh
python3 tests/iris_check.py "$D/kit"
python3 tests/iris_border_check.py "$D/kit"/iris.*/frame_024.png
NEX_ENGINE=wasm python3 tests/iris_check.py "$D/kit"
```

The oracle reads the PNG strip across the pupil independently of the
declared motion. It checks color balance, radius over time, sound energy,
exact still replay, changed seed, color-only edits and inverse motion.
At width 320 with seed 731, the expected radius spans about 35 to 58 px.
The separate border check covers a clamped-texture regression. The first
version had mean absolute adjacent-row channel variation 0.63 at the
upper center of frame 24. Padding the sampling domain brought it to 3.64.
This fixture-specific check does not score arbitrary prompts or realism.
