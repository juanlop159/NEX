# Direct a continuous portrait shot

[Watch the shots and inspect the misses](parallax-study/README.md) · [NEX lens](lens.nex) · [One complete job](shots/iris.json)

An assistant can run this source beta in a compatible environment that has a shell, Python, NumPy, Pillow, a built NEX binary and read access to [verified models](README.md#prepare-the-worker). See [portable workers](PORTABLE.md) for PyTorch and CPU requirements. A chat that cannot run processes can still prepare the JSON. Compute and storage depend on the host. No new package is required by the core language. SD 1.5, CLIP and TAESD weights remain separate.

## Prueba corta para ChatGPT, Claude, Gemini o una persona

Dale al asistente la rama `beta/neural-parallax` y este encargo.

> Desde la raíz de NEX, comprueba si tienes un ejecutor compatible y pesos verificados. Planea `--shot iris-cpu`. Si puedes ejecutar, genera el video, comprueba la recuperación con `--until 3` y `--resume` y entrégame el AVI, tres fotogramas y el recibo. Dime qué hardware usaste y qué se ve mal. Si solo puedes escribir el trabajo, entrégame el JSON y explica qué falta para ejecutarlo.

## Run from the repository root

Build with `sh build.sh` on a supported host. Set `WEIGHTS` to the absolute path of the trusted model directory. The first command below needs no model files. A plan expands the preset and checks the lens path before inference. Use a fresh folder per take.

~~~sh
NEX=bin/nex-linux-amd64
python3 tools/neural/shot.py --nex "$NEX" --shot iris-cpu
export NEX_CPU_WEIGHTS=stream
portrait() {
  python3 tools/neural/shot.py --shot iris-cpu --render --plates --nex "$NEX" --backend cpu --weights "$WEIGHTS" --out garden "$@"
}
portrait --until 3
portrait --resume
python3 tests/neural_parallax_evidence.py "$NEX" --render garden
~~~

The key count includes a separate prop and the first subject. The key writer atomically replaces the manifest after every complete file. Keep the model files, binary, backend, environment, job and source identical for resume. Incomplete decode directories are preserved. If decode stops, use `depth_take.py` with the existing `--keys garden/keys`, `--stage tools/neural/stages/orchard.json` and a fresh output directory. Pass the same NEX path, weights and `--plates`. A new stage can only change the prop transform or memory strength. Reuse comes from the diffusion keys. The decoder rebuilds the video.

For the two extended shots on Apple Silicon, use the same preflight with the corresponding preset and then run the commands below. Both commands also accept the Linux binary and CPU backend. The long shots were measured on Metal. CUDA remains unverified.

~~~sh
NEX=bin/nex-darwin-arm64
python3 tools/neural/shot.py --shot iris --nex "$NEX" --render --plates --backend metal --weights "$WEIGHTS" --out iris
python3 tools/neural/shot.py --shot sienna --nex "$NEX" --render --plates --backend metal --weights "$WEIGHTS" --out sienna
~~~

Open `render/motion.avi`. Each folder also contains lossless PNGs and a receipt. The optional `--plates` switch keeps the actor and opacity planes for analysis. Omit it to save space. Sample indices include both endpoints, so an eight-second path samples 129 images at 16 fps. Playback includes the last frame for one extra tick. NEX writes silent stereo samples in the AVI.

## Change the direction

Copy [Sienna](shots/sienna.json) and pass `--job my-shot.json` in place of `--shot sienna`. The two jobs are original 512 × 512 text-to-image requests. Use printable ASCII prompts of at most 256 characters each. Place the foreground against black. The mask uses brightness, so dark props or bright backgrounds can fail. Inspect the generated images and adjust the following arrays for each new subject.

| Field | Values in order |
| --- | --- |
| face | Pivot x and y on the original 512 canvas, radius in pixels, signed turn in degrees |
| camera | Focal length in pixels, signed lateral rail, forward travel, actor distance, background distance |
| object | Near distance, initial x and y relative to the optical center, initial width, wind amplitude in degrees, blur radius |
| guide | Strength of the reprojected clean features, 0 through 0.95 |
| stride and restart | Ticks between U-Net keys and first repeated denoising step |

Distances share one scene unit. Use a 1–12 s timeline, 4/8/12/16/20/24 fps, at most 240 intervals, 60 key intervals and 256 U-Net steps per base take. The stride must divide the rate. Projection preflight rejects folds, missing image support or invalid plane order. `--shot iris` and `--shot iris-cpu` include the [revised orchard stage](stages/orchard.json). Supply that stage explicitly when copying those JSON jobs. Preset shortcuts reduce repeated request text. [Token counts](parallax-study/tokens.json) use o200k_base, compact JSON with stage applied and only the literal `--shot NAME` selector. No inference or billing savings follow from this measurement alone.

## Add two timed blinks to Iris

Generate a second latent with noise constrained outside two eye regions. Check `pose/closed.png` for makeup, asymmetric lids and changes in face shape. Only run the second command for an acceptable pose.

~~~sh
python3 tools/neural/eyepose.py --keys iris/keys --weights "$WEIGHTS" --nex "$NEX" --spec tools/neural/stages/blink.json --out iris/pose
python3 tools/neural/blink.py --keys iris/keys --weights "$WEIGHTS" --nex "$NEX" --spec tools/neural/stages/blink.json --take iris/render --pose iris/pose --out iris/blink
~~~

The example is calibrated to a single adult subject at the measured pose. The eyelid program controls the sweep in decoder features. New seeds require new eye regions and visual review. There is no autonomous acting or face recognition.

## Reproduce the experiment

~~~sh
python3 tests/neural_parallax_check.py "$NEX"
python3 tests/neural_parallax_evidence.py "$NEX"
python3 tests/neural_parallax_evidence.py "$NEX" --render iris
python3 tools/neural/train_latent.py --keys iris/keys --nex "$NEX" --out repeat.json
python3 tools/neural/probe_latent.py --keys sienna/keys --nex "$NEX" --weights "$WEIGHTS" --out heldout
~~~

Fitting requires PyTorch. The probe costs another 72 U-Net steps. NEX evaluates the fitted parameters via `fusion.nex`. For the feature-memory ablation, use `depth_take.py` on the same keys with a stage setting `guide` to 0 and preserving the exact prop values. Name this parallel folder `control`. On macOS, compile `landmarks.swift` with `swiftc`. Run it on each folder's `clean/frame_*.png` and `frame_*.png` in order, redirecting output to `clean.jsonl` and `composed.jsonl` there. Run `python3 tools/neural/depth_review.py iris --out iris/review.json`. The detector is optional and never feeds the generator.
