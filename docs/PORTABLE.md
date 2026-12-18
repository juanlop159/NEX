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

## Director · controlled bilingual brief and feedback

See [the agent guide](../tools/portable/START.md) for the complete interface.
The portable kit runs the grammar, scene and meter in NEX. It accepts
one subject with a bounded set of ES/EN phrases. The grammar normalizes
case, vowel accents and separators, takes the longest known phrase,
rejects conflicting slots and stops on unknown tokens. It does not
understand arbitrary syntax, negation, or relationships between objects.
A successful plan confirms recognized controls, not semantic fidelity.

In a clean kit on a Linux host with Node, compare the decoded PNG tests
and the clip digests across engines. Keep Python assertions enabled.

```sh
python3 -Bu tests/director_check.py "$D/kit" > "$D/native.log"
NEX_ENGINE=wasm python3 -Bu tests/director_check.py "$D/kit" > "$D/wasm.log"
diff -u "$D/native.log" "$D/wasm.log"
```

The first stored PNG is metered on a regular grid at step max(1,
floor(width/192)). The 75th percentile uses integer weights 54/183/19
on display RGB, not radiometric exposure. For target T and observation
P, multiply gain by T(255-P)/(P(255-T)), clamp to [0.2,6], apply
255gx/(255-x+gx) to each channel of the original render and measure the
encoded proof. Stop within three levels, reject saturation or failure
after four iterations. The entire shot shares one curve to avoid
frame-to-frame pumping. This controls the opening exposure only.

The tests check independent luminance measurements, dim/bright changes
on identical source pixels, the side of the window and pupil trajectory
under a camera push. The camera uses a 2D crop. No general camera
simulation, anatomical accuracy or pretrained model is implied.
