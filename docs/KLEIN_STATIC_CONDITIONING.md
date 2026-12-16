# Static conditioning reuse in the Klein image trajectory

This opt-in native NEX optimization factors two time-independent operations
out of the monolithic Euler loop: the initial text input projection
(txt_in.weight), and the four-axis positional phases. The model, text context,
geometry, tile/panel configuration and backend are fixed for the invocation.
The text and image states inside the transformer, image projection, velocity
and all timestep modulation are recomputed on every iteration.

The prepared projection and phases are private in-process data. They are not
persistent weights, cross-job prompt caches, or trusted caller-supplied
checkpoints. The cache is not valid for another model, prompt, geometry or
backend. The existing stack returns freshly allocated residual outputs; the
native diagnostic checks exact cache immutability and first-step replay.

## Explicit route

Use the established verified prompt preparation and model asset instructions
in KLEIN_PROMPT.md. Run the normal monolithic route with one additional flag:

    python3 -B tools/klein_prompt.py render --out /private/job --nex /approved/nex --weights /approved/weights --qwen-manifest /approved/qwen-manifest.json --vae-source /approved/vae.safetensors --backend 0 --reuse-static --allow-render

Native seeded modes 2 and 3 select reuse for fixture and original geometry.
Modes 0 and 1 retain the baseline. The monolithic run receipt binds the
conditioning mode as static-projection/1 when enabled. A failed attempt is
retained under the existing contract. The staged route does not use this
cache yet; no cross-process reuse or checkpoint format change is implied.

## Analytical accounting, not a benchmark

For 512 text tokens, context width 7680 and hidden width 3072, the input text
projection performs 12,079,595,520 multiplication-accumulations per step.
Four steps reduce this component from 48,318,382,080 to 12,079,595,520 MACs,
avoiding 36,238,786,560 (75% of the text projection alone). Every other
transformer block operation remains.

At 512x384 (768 image tokens), projected text has a 12,582,912-byte
binary64 payload and positional phases have a 1,310,720-byte payload.
The raw text context is 31,457,280 bytes; its reference is dropped after
preparation on the new route. These logical payloads exclude VM/GC
overhead, transient projection panels, model files and all other state.
Neither measured peak RSS nor end-to-end speedup follows from these counts.

## Evidence

    python3 -B tests/klein_static_formula_check.py
    python3 -B tests/klein_static_conditioning_check.py /absolute/nex
    python3 -B tests/klein_seeded_check.py /absolute/nex
    python3 -B tests/klein_prompt_launcher_check.py

Author-side Linux execution of the first test passed with 336 synthetic
trajectory components exactly matching across four seeds and 1/2/4 steps;
a deliberately stale modulation control differed on every multistep case.
The test blob 713dc893250e5964c74c7f7019c72d8cc977ac2c and independent dense
flow oracle 56687f2c679d7125abbd0554e856f817e32fb388 were verified against
the repository. This control uses synthetic modulation and a dense Python
oracle, not the NEX runtime or original trained model.

Native tests check the full Euler trajectory against the existing reference,
exact baseline versus cached output, cache immutability, replay, and full
decoded RGB/PNG parity. Mocked host tests cover run receipt identity.
CI on Linux and Apple Silicon is pending. No local NEX binary is available
in the author environment; repository DNS is unavailable there.
No real-weight rendering, measured acceleration or visual-quality claim.
Main, historical goldens, tolerances and default route remain unchanged.
