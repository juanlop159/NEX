# Direct three shots with the same generated actor

[Spanish study and videos](continuity-study/README.md) · [Actor seed](portraits/sol-1721.json) · [Motion program](attention.nex) · [Damped guides](breeze.nex) · [Diffusion mask](continuity.nex)

This source beta uses the branch `beta/neural-continuity`. A phone or a chat can be the client. The execution host must have shell access, sufficient memory and storage, a built NEX CLI and Python 3.11+ with NumPy and Pillow. [Worker setup and file verification](PORTABLE.md) covers the separate requirements for inference, including model licenses. The examples use local paths on the host. Nothing downloads automatically.

### Encargo breve para otra IA

> En la rama beta/neural-continuity de NEX, lee tools/neural/CONTINUITY.md. Prepara «Sol, del jardín al puerto y a los faroles». Comprueba primero el plan. Si tienes un ejecutor autorizado con los modelos verificados, genera una prueba de los cuadros 0, 39, 80, 119 y 160 de cada escena, revisa las pupilas y el contorno del pelo y entrega el MP4 junto con los recibos. Si falta el ejecutor, devuelve el plan y los límites que encontraste.

### Plan and verify without models

From the repo root, build the version under review. The example uses Linux x86-64. On Apple silicon select `bin/nex-darwin-arm64`. For Linux ARM64 see [the documented cross-build](DOCKER.md).

~~~sh
sh build.sh
NEX=bin/nex-linux-amd64
python3 -B tools/neural/sequence_cut.py --nex "$NEX"
python3 -B tests/neural_continuity_check.py "$NEX"
python3 -B tests/neural_continuity_evidence.py "$NEX" --probe
~~~

Omit `--probe` if ffprobe is unavailable. The evidence verifier checks deposited PNGs, observed points, sampled luminance, NEX timing and receipts. It uses recorded Vision observations and does not rerun diffusion. View the files locally by opening `tools/neural/continuity-study/Visor.html` from the checkout.

### Generate with a verified worker

Set `WEIGHTS` to the host directory with the approved SD 1.5, CLIP, tokenizer and TAESD assets. Pick `--backend cpu`, `metal` or `cuda` for the actual host. CUDA support here is unverified. Choose a fresh output directory. A fresh preview still requires **78 diffusion steps** to build the shared actor, the closed pose and two new locations.

~~~sh
export NEX_CPU_WEIGHTS=stream
python3 -B tools/neural/sequence_cut.py --nex "$NEX" --backend cpu --weights "$WEIGHTS" --render --out scout --preview 0 39 80 119 160
~~~

Inspect the cast and the five PNGs per shot. When all four caches are available, use their explicit paths to render without repeating diffusion. Keep the NEX build and the source files unchanged. The worker refuses a scene from a different actor or binary.

~~~sh
python3 -B tools/neural/sequence_cut.py --nex "$NEX" --backend cpu --weights "$WEIGHTS" --render --out feature --actor scout/actor --pose scout/pose --port scout/set-port --night scout/set-night
~~~

A direct full generation uses the first command without `--preview 0 39 80 119 160` and with a new output directory. Each of the three folders contains a receipt, 161 PNGs and a silent AVI. Tick 160 is the return-to-neutral test. To export exactly 24 seconds use the first 160 frames of each shot. FFmpeg is optional.

~~~sh
ffmpeg -nostdin -n -framerate 20 -i feature/garden/frame_%03d.png -framerate 20 -i feature/port/frame_%03d.png -framerate 20 -i feature/night/frame_%03d.png -filter_complex '[0:v]trim=end_frame=160,setpts=PTS-STARTPTS[a];[1:v]trim=end_frame=160,setpts=PTS-STARTPTS[b];[2:v]trim=end_frame=160,setpts=PTS-STARTPTS[c];[a][b][c]concat=n=3:v=1:a=0[out]' -map '[out]' -an -c:v libx264 -crf 13 -pix_fmt yuv420p -movflags +faststart Sol.mp4
~~~

### Change the actor, location or movement

The short command selects this particular study. For another story use the separate components.

1. Generate a single fictional adult with `portrait_cast.py` and [calibrate its eyes, mouth and nose](ATTENTION.md). Inspect a matching closed pose. The source job contains text and a seed. There is no input photograph.
2. Copy [sol-port.json](scenes/sol-port.json). Its job drives fresh diffusion. Supply an ordered, simple silhouette in pixel coordinates at 512 × 512. The signed distance controls a soft transition measured in pixels. The translation is in multiples of eight. Keep the eyes, the full eyelid counterpose and the mouth inside the locked area. Use `recast.py --free` in a separate folder for a same-noise comparison.
3. Copy [sol-style.json](portraits/sol-style.json). Each eye contains an iris centre and radius. The pigment is RGB plus mix weight. Hair guides are monotonic in screen y with a pinned root, width, lateral travel in pixels and phase in radians. `breeze.nex` integrates three coupled damped degrees of freedom. The Python host distributes their movement through the neural feature field before decoding. It limits spatial compression and rejects folds.
4. Copy [departure.json](performances/departure.json) to change the acting. Positive eye yaw points screen-right. The light vector uses screen x and y with an implicit positive z. `--dry` removes the analytical iris and corneal pass. A wind value of zero isolates the optics. A blink at peak disables that pass.
5. Keep generated directories separate. The two commands below expect the preview caches from above.

~~~sh
python3 -B tools/neural/recast.py --nex "$NEX" --weights "$WEIGHTS" --backend cpu --actor scout/actor --spec tools/neural/scenes/sol-port.json --out free-port --free
python3 -B tools/neural/continuity_take.py --nex "$NEX" --weights "$WEIGHTS" --backend cpu --actor scout/actor --pose scout/pose --scene scout/set-port --rig tools/neural/portraits/sol-rig.json --style tools/neural/portraits/sol-style.json --score tools/neural/performances/departure.json --wind .94 --light -.64 -.61 --out wind-study
~~~

The host reuses a calibrated actor latent at every denoising step. In the released area, text and noise determine the content. Every pose starts from a scene's cached representation and runs the final neural decoding block. The optical layer is analytic. Existing highlights, shadows and skin lighting may conflict with the new environment. Full profile turns, free camera or body motion, general identity transfer and unrestricted prompt interpretation remain open.
