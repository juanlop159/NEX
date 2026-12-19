# Direct an actor and reuse the motion

[Videos and controls](attention-study/README.md) · [NEX timing program](attention.nex) · [Editable scene](performances/return.json) · [Worker setup](PORTABLE.md)

Use the source beta `beta/neural-gaze`. A person or assistant with
shell access can build NEX from the repository root with `sh build.sh`.
The plan, control export and replay require Python 3.11+, NumPy, Pillow
and the built CLI. Generation also requires an authorized host with the
separately licensed and verified SD 1.5, CLIP and TAESD files. Use the
host's own file paths. No network service or secret is required by the
renderer. Machine time and storage still depend on the execution host.

## Encargo para ChatGPT, Claude o Gemini

> Usa la rama beta/neural-gaze de NEX. Lee tools/neural/ATTENTION.md.
> Planea «Sienna mira alrededor y sonríe» y entrega también los controles.
> Si ya tienes permiso de cómputo, un ejecutor y los modelos verificados,
> genera el video y comprueba los cuadros 0, 32, 49, 106, 178 y 320.
> Devuelve la película, los tiempos, el recibo y los defectos que veas.
> Si falta el motor, conserva el plan y dime qué pudiste ejecutar realmente.

## Three directions

Choose Iris, Sienna or Cedar. The parser consumes the entire instruction.
These phrases select a score, and the actor name selects a separate rig.
Use a fresh path per output. Choose the executable built for the host.

~~~sh
NEX=bin/nex-linux-amd64
python3 -B tools/neural/conduct.py "Iris mira alrededor y sonríe" --nex "$NEX" --export controls.json
python3 -B tools/neural/conduct.py "Sienna looks around" --nex "$NEX" --right-first
python3 -B tools/neural/conduct.py "Cedar sonríe" --nex "$NEX"
~~~

- `looks around and smiles` or `mira alrededor y sonríe` gives four beats over 16 seconds at 20 fps.
- `looks around` or `mira alrededor` isolates eye direction for four seconds at 16 fps.
- `smiles` or `sonríe` holds the camera and head still for three seconds at 16 fps.

For rendering, supply `WEIGHTS` and use the actual backend. On Apple
Silicon use `NEX=bin/nex-darwin-arm64` and `--backend metal`. Linux arm64
uses the build described in PORTABLE.md. The commands below plan no
automatic download. A fresh run generates the subject from text and
noise, then generates a constrained closed-eye pose when required.

~~~sh
export NEX_CPU_WEIGHTS=stream
python3 -B tools/neural/conduct.py "Sienna mira alrededor y sonríe" --right-first --nex "$NEX" --render --backend cpu --weights "$WEIGHTS" --out right
python3 -B tools/neural/conduct.py "Sienna looks around and smiles" --nex "$NEX" --render --backend cpu --weights "$WEIGHTS" --actor right/actor --pose right/lids --out left
ffmpeg -nostdin -framerate 20 -i left/result/frame_%03d.png -c:v libx264 -crf 13 -pix_fmt yuv420p -movflags faststart left.mp4
~~~

Inspect `actor/subject.png` and `lids/closed.png` before using a new
performance. The result directory contains original PNGs, a receipt
and a silent AVI. A 16-second trajectory samples both endpoints, so
321 frames play for 16.05 seconds. Add `--preview 0 32 49 106 178 320`
to decode only those poses. Preview skips the AVI. It still generates
the actor and eyelids unless supplied. If a pose fails inspection, keep
the old attempt and recast the eyelids with a different job.

## Use a different face or a different program

A score describes time. A rig describes spatial proportions on one
generated actor. The NEX program emits ten values per tick in the
order given by the export's `channels` array. Another renderer can read
`rows[i]` at `i / score.fps`. It needs its own mapping to geometry.
Positive yaw points toward screen right, positive pitch points down.
Head and eye angles are in degrees. Corner, cheek, lid and blink
activations use 0–1. Brow and breath controls are signed. Use
`--right-first` to invert the two horizontal angles while retaining
all other channels. The supplied examples test facial motion only.

Copy [return.json](performances/return.json) and edit `cues`. Each row
contains onset, arrival, end of hold and release time in seconds,
then gaze yaw, gaze pitch, brow, smile and head yaw. Separate the cues.
The eye moves before the head. Left and right lip corners and the
upper cheek have distinct timing. `blinks` holds peak tick numbers.
Use 16, 20, 24 or 30 fps. The planner accepts up to 959 intervals.
The measured long shot uses 320. Long exports also depend on the
existing 128 MiB AVI limit.

To register a new subject, provide a plain 512 × 512 job like
[cedar-1204.json](portraits/cedar-1204.json). Use a single unoccluded
face. You can use a compatible landmark observer on that generated
subject or supply a manually checked rig that matches the job.
The example uses [the optional Vision observer](landmarks.swift)
**only for registration and evaluation**. For Linux use the included
rig JSON files directly for the corresponding presets. A new seed
needs new calibration. The model can miss the framing even with a
detailed prompt. No external photograph is needed.

~~~sh
python3 -B tools/neural/portrait_cast.py --nex "$NEX" --job tools/neural/portraits/cedar-1204.json --backend cpu --weights "$WEIGHTS" --out actor
python3 -B tools/neural/attention.py --actor actor --observation observation.json --out rig.json
python3 -B tools/neural/portrait_take.py --nex "$NEX" --rig rig.json --score tools/neural/performances/fixed.json --actor actor --backend cpu --weights "$WEIGHTS" --render --out smile
~~~

The registration file is a single JSON record containing one entry under
`faces`, with `leftEye`, `rightEye`, `outerLips` and `nose` as arrays of
normalized [x,y] points relative to the entire image, origin at top left.
For eyelids, adapt [cedar-sleep.json](portraits/cedar-sleep.json) to
the generated eye boxes. Run `portrait_cast.py` with the new file as
`--job`, the original `--actor actor` and a fresh `--out lids`. Use
`--pose lids` with the blink score. Blink times come from the score.
The older pose format also carries legacy peaks, which do not override
the score. For a fixed mouth-only control add `--mouth-only` to the
fixed shot. This intentionally keeps the lower face and clock identical.

The host caches TAESD features preceding layer 17 and verifies that the
cached suffix reproduces the entire neutral decode exactly. A calibrated
head relief and inverse rotation on a visible hemisphere drive the pose.
The host samples the neural features and decodes the final block anew.
No frame feeds back into a later one. This is a controlled portrait
animation with a limited range of motion. Eye color, catchlights,
occlusion and unseen surfaces can still fail. It cannot guarantee
identity after generating a new scene from a different seed.

## Check the evidence

~~~sh
python3 -B tests/neural_preflight_check.py "$NEX"
python3 -B tests/neural_attention_check.py "$NEX"
python3 -B tests/neural_conduct_check.py "$NEX"
python3 -B tests/neural_attention_evidence.py "$NEX" --probe
~~~

Omit `--probe` if ffprobe is unavailable. The other checks require no
weights. The evidence test uses original PNG patches and recorded
observations. It does not run Vision or the diffusion model again.
