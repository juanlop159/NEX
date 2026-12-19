# Direct a smile in NEX

[Compare the portraits](gesture-study/README.md) · [NEX grammar](perform.nex) · [Motion field](expression.nex) · [Prepare a worker](README.md#prepare-the-worker)

Use the source branch `beta/neural-expression`. An assistant needs a shell,
a compatible NEX binary, Python 3.10+, NumPy and Pillow to plan a shot.
Rendering uses optional [model workers](PORTABLE.md) and separately
licensed, verified files for SD 1.5, CLIP and TAESD. The commands below
read local files. They do not install software, fetch weights or call
a remote renderer. A chat with no shell can still provide a direction.
Compute, memory and storage come from the machine executing the job.

## Encargo breve para otra ventana

> En la rama beta/neural-expression, lee tools/neural/PERFORM.md. Prueba
> «Iris sonríe levemente al inicio». Si tienes una terminal, genera primero
> el plan. Solo si ya cuentas con modelos verificados y permiso de cómputo,
> ejecuta la toma corta para CPU en una carpeta nueva. Devuelve el video,
> el fotograma de máxima expresión, los recibos y cualquier fallo. Declara
> la arquitectura, el lugar de ejecución y si reutilizaste una toma.

## Plan first

Run from the repository root with a recent local build from `sh build.sh`.
Choose `bin/nex-linux-arm64` for Linux ARM64 or `bin/nex-darwin-arm64` for
Apple Silicon. No weights are needed to print the plan.

~~~sh
NEX=bin/nex-linux-amd64
python3 -B tools/neural/perform.py "Iris sonríe al final" --nex "$NEX"
python3 -B tools/neural/perform.py "Sienna smiles at the beginning" --nex "$NEX" --refine
python3 -B tools/neural/perform.py "Iris smiles slightly at the end" --nex "$NEX" --short
~~~

Use one of the following patterns. Square brackets mean optional words.

- `Iris|Sienna sonríe [levemente] [al inicio|al final]`
- `Iris|Sienna smiles [slightly] [at the beginning|at the end]`

Names are case-insensitive. Plain `sonrie` is accepted. The parser consumes
the entire line. Other actors, emotions, mixed languages, contradictions
and trailing conjunctions fail. The short option selects the two-second
Iris trajectory. The default gesture occurs late for long Iris and early
for Sienna or short Iris. The lighter gesture scales two spatial controls
to 60%. Actual mouth-width changes depend on projection and decoding.

## Render from text and noise

Supply an absolute path in `WEIGHTS` to the prepared worker files.
Use a fresh destination for every invocation. CPU streaming reduces
resident weights. For M4 omit the streaming variable and use
`--backend metal` with the matching binary. CUDA is unverified here.

~~~sh
export NEX_CPU_WEIGHTS=stream
python3 -B tools/neural/perform.py "Iris smiles slightly at the end" --short --nex "$NEX" --render --backend cpu --weights "$WEIGHTS" --out take
python3 -B tests/neural_parallax_evidence.py "$NEX" --render take/base
~~~

Compare `take/base/render/motion.avi` to `take/result/motion.avi` and
`frame_012.png` in both folders. The worker keeps the plan, expanded gesture,
base diffusion keys, lossless images, clean layers and receipts. The short
trajectory has 17 samples at 8 fps including both endpoints. The longer
ones have 129 or 97 at 16 fps. The exported actor view is 448 × 448.
NEX writes a silent AVI. For MP4 with a locally available FFmpeg, replace
the rate with the plan's fps if needed.

~~~sh
ffmpeg -nostdin -framerate 8 -i take/result/frame_%03d.png -c:v libx264 -crf 14 -pix_fmt yuv420p -movflags faststart take/preview.mp4
~~~

## Change one instruction on an existing shot

Reuse the original `keys` and `render` directories with their `--plates`
outputs, identical binary, backend and model files. Optional `--steady`
takes [stabilized frames](STEADY.md) derived from the same render.
Only the long Iris study includes the extra [blink pass](PARALLAX.md).
It is separate from the basic prompt command.

~~~sh
python3 -B tools/neural/perform.py "Iris sonríe al inicio" --short --nex "$NEX" --render --prepared take/base --weights "$WEIGHTS" --out early
python3 -B tools/neural/perform.py "Iris sonríe al inicio" --short --nex "$NEX" --render --prepared take/base --weights "$WEIGHTS" --refine --out refined
~~~

NEX expands a field of displacements and three staggered activation curves
in the subject's coordinates. The host projects each original latent pose
separately. The default route moves existing latent features, then decodes
the affected frames. It needs zero additional U-Net steps. A bounded change
in squared color is added below the eyes with foreground attenuation.
An opaque foreground, the outer image and neutral frames are protected
before video compression. Fine detail may shimmer. This is a calibrated
motion over two seeded portraits. The system cannot infer the same
calibration for an arbitrary face, unseen pose, hand or speaking shot.

The optional `--refine` repeats three late diffusion steps on every other
active pose and interpolates residuals relative to the projected anchor.
Each step uses the full U-Net. The result is spatially gated during
composition. The long runs add 66 and 48 steps. The short one adds 9.
For an explicit stop and resume on the short early gesture, run the
commands below in the same environment. Preserve the incomplete folder
if a command fails.

~~~sh
gesture_keys() {
  python3 -B tools/neural/expression_keys.py --keys take/base/keys --spec early/spec.json --nex "$NEX" --weights "$WEIGHTS" --out poses "$@"
}
gesture_keys --until 1
gesture_keys --resume
python3 -B tools/neural/expression_take.py --keys take/base/keys --spec early/spec.json --nex "$NEX" --weights "$WEIGHTS" --take take/base/render --poses poses --out continued
~~~

## Verification

~~~sh
python3 -B tests/neural_expression_check.py "$NEX"
python3 -B tests/neural_expression_evidence.py "$NEX"
~~~

The second command replays recorded landmark measurements and hashes
without a detector or model. Optional `--probe` checks the bundled MP4
streams with ffprobe. Optional `--tokens` uses tiktoken with an existing
o200k_base cache. For a fresh measurement, use the [Vision observer](PARALLAX.md)
on both the base and result. Save each layer's measurements as `clean.jsonl`
and `composed.jsonl` in its parent take directory. Then run the next
command. The score checks movement and reports the complete-detection
criterion separately from command success. Review the actual video too.

~~~sh
python3 -B tools/neural/expression_review.py --source take/base/render --take take/base/render --folder take/result --out take/score.json
~~~
