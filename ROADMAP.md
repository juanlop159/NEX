# NEX roadmap — measurable gates, not release promises

The enduring owner-defined engineering direction is [docs/DIRECTION.md](docs/DIRECTION.md).
Use it alongside this measurable development register.

[![Development register](assets/atlas.png)](roadmap.json)

The public register is maintained in [roadmap.json](roadmap.json). Its generated [interactive atlas](docs/index.html) and SVG share one source. Each gate states its bounded scope, prerequisites and evidence or plan. Counts are not overall completion estimates. The historical roadmap below is retained for context.

The [Penumbra beta](tools/neural/penumbra-study/README.md) follows a rejected close-up from text through recovery, a blink and a moonlit turn. The local replay matches both movies, including audio. Compare the [closure](tools/neural/penumbra-study/cierre.png) with the [reopening](tools/neural/penumbra-study/apertura.png). A second edge and uneven motion between the face and hair remain open.

The [Faceta beta](tools/neural/faceta-study/README.md) tests whether skin texture follows a head turn. Compare [the harbor](tools/neural/faceta-study/muelle.mp4) and [the station](tools/neural/faceta-study/anden.mp4). Both portraits pass the local texture test before relighting. Both still fail parts of it at night.

The [Vigía study](tools/neural/vigia-study/README.md) turns a short Spanish or English cue into a four-second portrait with stereo sound. It measures decoder-only replay, blink detail and two light directions on projected depth. [Watch the harbor](tools/neural/vigia-study/muelle.mp4) or [the station](tools/neural/vigia-study/anden.mp4).

The [Orilla study](tools/neural/orilla-study/README.md) follows one text-only adult portrait into a harbor scene. The beta measures eye detail, moonlight, skull motion, prefix reuse and a stereo cue over 24 frames. Short turns still show a rigid jaw and silhouette artifacts. Track full CPU generation separately from the M4 run.

The [Dupla study](tools/neural/dupla-study/README.md) separates two centered text-to-image trajectories after six shared steps. Three synthetic subjects have independent-noise, common-framing and unlit controls. The registered nose and mouth errors stayed below 2% of eye separation in these three lit pairs. Eye texture degraded with directed light. Location fidelity, larger pose changes and external CPU generation remain open.

The [Cine kit](tools/acting/CINE.md) tests source-bound plans independently of the host binary. One isolated Metal shoot reproduced the audition exactly. Track cross-architecture execution separately from the Linux build and package checks.

The [two-take study](tools/acting/study/splice/README.md) joins different performances of a common portrait during an open-eye turn. Three pairs span 758 frames. An independent search checks timing, 48 kHz audio and registered texture against different synthetic subjects. Validate broader motion, appearance across independently generated portraits and Ubuntu execution separately.

The [night eye study](tools/acting/study/bounce/README.md) pairs 760 frames with and without gaze-coupled bounce. Correlation peaks stayed at zero displacement in 1,520 eye windows per format. A fixed region gained contrast in one turn. Test more actors and stronger yaw before generalizing to facial identity.

The [cloth experiment](tools/acting/CLOTH.md) compares garment recovery with the actor before compositing. Coverage includes 760 frames and twelve independent color samples. More work is needed for translucency, the outer contour and independently moving clothes.

The [corneal light experiment](tools/acting/CORNEA.md) checks the eye apertures over 760 frames. The blind comparison tied. Keep the change experimental until a perceptible benefit is demonstrated.

The [station clock beta](tools/acting/DIAL.md) tests a timed, lit prop on two generated plates and measures the recorded second hand after H.264 compression. Unsupported or ambiguous faces require an explicit anchor.

The [hair transmission beta](tools/acting/FIBER.md) measures clear gaps over 1,040 frames and checks a protected face over 1,200 frames. Open work includes garment edges, silver highlights, side lighting and semantics of generated details.

The [wide shot beta](tools/acting/PANORAMA.md) keeps the existing performance and AAC timeline in a 16:9 frame. Remaining work includes hair edges, believable background extensions and continuous motion evaluation.

The [night contour beta](tools/acting/CONTORNO.md) measures foreground boundaries, occlusion and edit costs. Remaining gates include readable locations, profile anatomy and external reproduction.

The [paired iris and edit beta](tools/acting/AJUSTA.md) checks optical registration, preservation outside the eyelids and shorter instructions for edits. Keep it opt-in while testing additional identities, partial occlusion and cross-platform execution.

The [single-command portrait beta](tools/acting/RUEDA.md) tracks command length, interruption recovery and head motion. Keep volume opt-in until separate identities win blind comparisons across locations and lighting changes. Remote rendering and platform conformance remain separate checks.

North star: a general-purpose language with typed numerical kernels, a semantic scene graph and one deterministic timeline for image, motion, physics and sound. Source-generation tools should produce editable NEX source, not opaque pixels; neural models may later become optional operators. Do not claim superiority without independent reproducible benchmarks.

| Milestone | Deliverables | Acceptance gate |
|---|---|---|
| 0.0.5 Resonance | analytic ray/sphere, approximate reflection/shading, ballistic motion, modal stereo audio, AVI export | self-host fixed point; matching baseline/sparse audio; 72 decoded video frames and identical PCM |
| 0.0.6 Physis | stratified sampling, Fresnel, Snell, Beer-Lambert, planetary scene, tuned stiff-string synthesis | analytic ray and frequency tests, rendered images, PCM pitch check, video smoke test |
| 0.0.7 Distribution | public repo (owner approval), tagged releases, macOS CI, checksums, transactional updates and rollback | install/run on physical M4; verify signed release manifest; rollback test |
| 0.1 Language core | explicit i64/f32/f64, shape types, effect contracts, structured diagnostics, defined overflow | specification and conformance suite; no silent precision changes |
| 0.2 Native compute | typed SSA IR, ARM64 machine code and ABI, SIMD; Metal compute lowering for pure kernels | compare identical kernels CPU/GPU with device time, compilation time, peak memory and precision |
| 0.3 Media graph | declarative scenes, reusable assets, camera/lights, acceleration structures, path tracing, vertical templates, audio DSP graph | deterministic frames and sound, 1080p vertical demo, measured quality and time against comparable engines |
| 0.4 World | scene graph with fixed timebase, collision solver, materials, modal sound and spatialization; cache static nodes and re-render dirty nodes | measured contact timing, energy drift, reproducibility, audio/video alignment |
| 0.5 Neural | tensor operations, autodiff, checkpoint format, quantization, constrained model inference and training small networks | compare output against reference and memory/throughput; use licensed weights/data |
| 0.6 Synthesis | Automated candidate kernel synthesis and equivalence checks; restricted symbolic rewrite engine | exact integer rules proved or checked independently; fallback on unsupported transformations; no general optimality promise |
| 1.0 | bootstrap compiler/runtime in NEX, documentation, tooling, stability and interoperability | reproducible bootstrap, independent tests, stable ABI and release audit |

Prior art: Remotion (https://www.remotion.dev/docs/), Taichi (https://docs.taichi-lang.org/), Apple Metal (https://developer.apple.com/documentation/metal/performing-calculations-on-a-gpu). Competitors already exist; investigate Blender, Faust, MLX and others before any comparative claims. Distinguish programming language from trained generative model; frontier visual quality requires models/data/compute or sophisticated rendering and assets.

### Physical law registry design (next)
- Every law has units, domain, assumptions, numerical error bound or validation reference. No claim to encode all laws or prove all theorems.
- Add unit-aware quantities (m, s, kg, Hz, Pa, K) and dimensional checks to the typed IR. Store exact integer/rational expressions separately from floating point approximations.
- Optics: energy-conserving BSDFs, spectral sampling, light transport equation, multiple importance sampling, BVH; validate against reference scenes and convergence curves.
- Acoustics: wave equation, digital waveguides, measured instrument/room impulse responses where licensed, radiation, nonlinear reed models, fractional delays and anti-aliasing; compare pitch, spectra, decay, transient and listening tests.
- Physics: Newtonian mechanics, symplectic integrators, contact dynamics and stability; fluid/thermal/electromagnetic solvers only where the problem requires them, with explicit boundary conditions and error tests.
- Numerics: automatic symbolic simplification with verified rules, interval arithmetic, FFT, linear algebra, adaptive solvers and error budgets. GPU/ARM64 lowering before attempting high-resolution video at interactive speed.
- Neural: distinguish trained model quality from rendering accuracy; optional learned operators conditioned on explicit scene state. Assess on held-out tasks, not cherry-picked examples.

## 0.0.7 MATTER and revised general-purpose direction
- Delivered: material/string parameter model, strike/pluck/bow/pickup, bounded exact math, linear solver, conservation-of-atoms checker, text file output, static web example. Regression passes on Linux.
- Gate A (foundation): verify actual M4 install, reproducible builds, publish after owner review, license, CI, signed releases and rollback. No claim of completed distribution.
- Gate B (general purpose): exact integer types, floats with defined semantics, structs, generics, effects, memory safety, modules, package manager, native ARM64 and WASM, debugger/LSP. Tests: conformance and differential testing, fuzzing, memory and runtime benchmarks.
- Gate C (scientific semantics): dimensions/units, reusable equations + validity domain, numerical error estimates, sparse/dense solvers, symbolic rewrites with proof obligations. Material parameters with provenance/uncertainty. Test conserved quantities and convergence against analytical cases.
- Gate D (systems/web/security): file/network APIs, HTTP/TLS via audited implementations or system APIs, sandboxing, explicit capabilities, standard cryptography (not homemade production crypto), data formats, web compilation; benchmark comparable workloads and security audit.
- Gate E (creative): Metal/SIMD, path tracing, coupled structural/acoustic solvers, scene timeline, procedural and neural generation, physically calibrated instruments; compare image/audio/video against reference datasets and professional engines under equal resources.
- Gate F (AI): tensors, autodiff, quantization, inference, import open weights with license review; small reproducible training, hardware-aware optimization and verified candidate rewrites. Compare accuracy, throughput, RAM and energy. Frontier training requires resources outside a 16GB M4.
- Adoption: honest documentation, examples, compatibility, developer ergonomics, published benchmarks and external review. No universal superiority claims.

## LOGOS 0.0.8 — delivered experimental branch
- Two guarded semantic loop rewrites in the NEX frontend; no change to floating evaluation outside proven domain; raw build and explain; stack-flow validation. Tests, independent differential oracle, fixed point and benchmark passed on Linux.
- Next core gate: explicit i64/f64 with documented overflow, literal representation, typed IR and conformance tests; then direct ARM64 lowering. macOS install and release infrastructure remain outstanding.

## 0.0.9 — AXIOM (experimental)
- Delivered: checked signed i64 runtime values, explicit exact f64 conversion, dual-VM regression and differential oracle. Signed-release updater with manual check/install, opt-in automatic command-triggered updates and rollback, release packaging tool and CI template.
- Not yet delivered: static types, typed SSA, native ARM64 backend, Metal. The Go host still implements checked primitives and update infrastructure.
- Next gates: physical M4 install and full tests, integrate reviewed changes, public repository and owner-controlled release key; then typed signatures/type checker, IR verification, ARM64 lowering and SIMD. No public release until CI and licensing review.

## 0.0.10 — Native preview

- NEX-written ARM64 instruction generator and Mach-O object writer, with checked i64 addition, subtraction, multiplication and negation, locals, and explicit return. Restricted straight-line subset; not a full native compiler.
- Independent instruction simulation and LLVM disassembly locally; Apple Silicon execution is gated by CI. The generated object has no Go/VM dependency; linking still uses the system linker.
- CI-built prebuilt archives and an explicitly marked prerelease publishing gate. No Go needed to install prebuilt NEX. Official signed auto-updates remain blocked on owner-controlled signing key and release verification.
- Next: typed control-flow IR, function calls and native ABI, memory and array representation, direct executable writer and then compiling the NEX compiler itself to native code.

## Current foundation — December 2026

The preceding milestones are historical records or plans, not current capability claims. The public repository is now `juanlop159/NEX` (same repository ID and history).

- FORGE 0.0.11 is a downloadable preview. The tested source additionally supports direct ARM64 ELF/Mach-O images, embedded ad-hoc signatures, local bounded i64 lists, and self-tail recursion. Physical M4 execution has been confirmed for the direct signed list demo (exit status 245).
- ANVIL 0.0.12 is released as the first signed release (v0.0.12, Ed25519 manifest). Artwork is generated from an actual signed executable and checked independently. The next release is 0.0.13 LEDGER: the package manager (docs/PACKAGES.md) with PLATE 005.

- STUDIO 0.0.14 (published): compositing, colour, keying, audio and analysis kernels checked against NEX references and independent oracles ([docs/STUDIO.md](docs/STUDIO.md)); music theory and sheet music checked like a program ([docs/MUSIC.md](docs/MUSIC.md)); PLATE 008. It composes by code; it is not a generative model and it does not read video. The media timeline still has no sound in its graph, so that gate stays planned.
- LISTEN 0.0.15 (published): tempo, metre, key and swing measured from sound, each with its strength; accuracy surveyed on 240 independent synthetic pieces and published with its misses ([docs/MUSIC.md](docs/MUSIC.md#listening-liblistennex)); PLATE 009. Synthetic pieces only: no real recording has been measured, and fast pieces can read at half tempo.
- SPACE 0.0.16 (published): delay, reverb and gate kernels; delay and reverb checked against their analytic transfer functions, the gate against a numpy reference, 27 mutations of the kernels all caught ([docs/STUDIO.md](docs/STUDIO.md)); PLATE 010
- VECTOR 0.0.17 (published): paths, exact-coverage fills, strokes with joins, caps and dashes, gradients, boolean operations and an SVG reader and writer in the host, with `lib/vector.nex`; the coverage, flattening, strokes, dashes, gradients and booleans are checked against NEX references, numpy exact clipping, matplotlib Agg and resvg at 16x, and 68 hand-written mutants of the kernels are run against the checks ([docs/VECTOR.md](docs/VECTOR.md)); PLATE 011. Host only: nexvm has no kernels. No speed claim against any renderer.
- SPACE 2 0.0.18 (candidate): a gate with lookahead and a filtered key (`audio_gate2`, which is `audio_gate` bit for bit with its new arguments off), convolution with an impulse response by partitioned FFT (`audio_convolve`), a modulated delay for chorus and flanger (`audio_modfx`) and `lib/space.nex`, which builds the impulse response of a box by the method of images and measures reverberation time; checked against numpy, scipy, exact integer sums, a mirror-by-mirror construction and the lattice law, with the differences from Sabine and Eyring reported, and 108 hand-written mutants of the kernels and the library are all caught (five more, argued to be equivalent, survive and are listed) ([docs/STUDIO.md](docs/STUDIO.md)); PLATE 012. Host only. Synthetic signals and `audio_voice` only: no real recording, room or impulse response was used.

### Next gates toward a native bootstrap

| Gate | Work | Evidence required |
|---|---|---|
| Memory | Explicit layouts, bounded storage, checked indexing, ownership, then dynamic allocation | differential tests, invalid access traps, allocation lifetime tests |
| Values | Byte strings, byte buffers, exact integers, conversions and typed function signatures | byte-for-byte I/O and conversion tests; reject invalid types |
| Runtime | File I/O, arguments, diagnostics and allocation on supported OS ABIs | native programs reproduce VM outputs; platform failure tests |
| Compiler | Compile lexer, parser, analysis and emitter into native code | native compiler compiles its own source and reproduces output without the Go host |
| Release | Versioned installers, reproducible art, checksum verification and owner-controlled signing key | independent installation, rollback and signature verification |
| Compute | SIMD, typed optimization and Metal | matched workloads, precision, measured timings and memory |

The bootstrap remains hosted in Go; bounded lists are not a general heap, and local code signatures do not authenticate release publishers. Keep the main branch on tested changes and publish new version tags only after both platform gates pass.

### Native bootstrap foundation

The direct-image and object paths accept [typed signatures and borrowed
collections](docs/NATIVE_ABI.md). Mutable bytes use bounded dynamic
allocation with frame lifetime. The first [native scanner](docs/NATIVE_LEXER.md)
consumes those buffers and reports token spans. Native compiler self-build
remains an open gate. Next validate file input and scanning across buffer
boundaries on both OSes, including split escaped strings, identifiers and
numbers, before porting the parser.

### Lab and distribution checkpoint

- NEX Lab, isolated execution traces, raw/optimized comparisons and graph-preserving snapshots have passed Linux and Apple Silicon CI. The current terminal adapter still uses the Go host. A saved snapshot is data plus trusted function definitions; restore compiles definitions, not historical cells.
- 0.0.12 packaging candidate (reconciled with native ABI, lexer and parser) adds the actual executable study and guides to the versioned install and verifies the installed lab under a Go-free PATH. Publication still requires a reviewed art candidate and complete CI on the final combined source. Native bootstrap work continues separately; do not infer general heap or native I/O from this tooling work.

### Cross-domain systems research

See [NEX systems research](docs/SYSTEMS_RESEARCH.md) for a proposed shared model of biological regulation, physical systems, music and adaptive computation. The initial bounded control and conserved-exchange library is a candidate with dual-VM tests. It is not a clinical model or an adaptive runtime. Native self-hosting remains the critical path.

### Native self-hosting seed (verified, 5 December 2026)

[`bootstrap/`](bootstrap/README.md) contains `nexc0`, a compiler for NEX-0 (the
bootstrap subset: i64 functions, control flow, string literals and a checked
arena) written in NEX-0. The hosted VM runs it once (stage 0); from then on the
native compiler rebuilds itself without Go, a C toolchain, an assembler or a
linker, and `nexc1 = nexc2 = nexc3` byte for byte on macOS (Mach-O, ad-hoc
signature computed in NEX) and Linux (static ELF). `tests/bootstrap_native.py`
checks the fixed point, cross-target agreement between the VM and native code,
independent image parsing and page hashes, differential conformance, a Python
i64 oracle, trap and diagnostic behaviour.

This is a seed, not the language. The full NEX compiler still runs on the Go
host. Next gates, in order: (1) structured data in NEX-0 (records over the
arena, byte strings as values) so the compiler stops encoding layouts by hand;
(2) modules instead of a file list; (3) port `core/compiler.nex` and the VM
runtime so complete NEX programs compile natively; (4) ~~a recoverable,
OS-backed heap with lifetime rules~~ done for NEX-0, see below; (5) libSystem
binding on macOS.

### OS-backed memory and heap lifetimes (verified for NEX-0, 6 December 2026)

NEX-0 programs can request memory from the operating system (`sys_map`, an
`mmap`), return it (`sys_unmap`), cap their own appetite (`sys_cap`) and open
heaps in it (`heap_open`/`heap_close`). The arena limit that every access is
checked against moves only when the kernel call succeeds, memory that is
released is outside the arena again, refusal is a value the program can handle
and misuse is a trap. The hosted VM simulates the same contract and the two
are compared program by program; a Python model predicts the output of random
programs. See [docs/HEAP.md](docs/HEAP.md) for the design, the evidence and
what it is not: capacity is fixed at open, release is stack-ordered, there is
no general-purpose allocator, no performance claim, and the full NEX runtime
does not use it yet.

### Native VM without Go (verified, 5 December 2026)

[`bootstrap/vm/`](bootstrap/vm/README.md): the NEX VM written in NEX-0 and
compiled by the self-hosted seed compiler. `nexvm run core.json FILE.nex`
compiles FILE with the NEX compiler inside the native VM and runs it. All 44
programs in `tests/` and `examples/` match the Go host (status, stderr,
stdout, files); `sin/cos/exp/log` are bit-identical to Go on ARM64 and, unlike
the Go host, identical on every platform. It is about 3.5–4× slower than the
Go VM today.

`bootstrap/cycle.sh` closes the loop: nexvm runs the seed compiler's stage 0
(output identical to the Go-hosted stage 0), the seed compiler rebuilds nexvm,
and nexvm regenerates `core.json` byte for byte. Go is needed only to obtain
the first nexvm. Next gates: (1) publish a seed binary with a verified hash so
a release can start without Go; (2) a non-moving large-object space and a
faster interpreter; (3) the lab, updater and remaining commands; (4) types
and structured data in NEX-0 so the runtime stops encoding layouts by hand.

### Prompt-only neural stills · experimental worker

[Neural worker](tools/neural/README.md) adds an optional Apple Silicon
experiment on a clean main base. NEX controls text, noise, CFG, DPM++ 2M
and PNG. MLX runs the neural layers. Local M4 evidence covers small FP64
component comparisons, rectangular outputs and a same-noise prompt pair.
Open gates include external verification, Linux acceleration, full
trajectory checks, prompt fidelity, hands and group anatomy. No video
or competitive parity claim.

### Explicit CPU worker and local detail experiments

[Portable neural worker](tools/neural/PORTABLE.md) adds a PyTorch FP32
host alongside Metal and a NEX latent restart with exact exterior
preservation. The M4 ran both routes. Linux container tests exercised
the region math and real decoder. Independent end-to-end Linux inference,
CUDA validation and reliable hand geometry are still open. Regional
candidates can drift or add subjects. Keep the original and review all
alternatives manually.

### Bounded hand trials and low-token assistant requests

[Loop experiments](tools/neural/LOOP.md) add per-step region protection,
a pixel-preservation check, optional hand-pose screening and small
template edits for images and STUDIO videos. Open gates include external
Linux full inference, palm orientation, anatomy under occlusion, identity
across poses, independent comparisons and learned video. Token counts
cover JSON request payloads only.

### Facial features, texture and compact variations

[Contour experiments](tools/neural/contour-study/README.md) test automatic
same-shot feature protection, bounded NEX luminance edits, spread-hand
silhouette checks and two to four edits per assistant request. Still open
are independent anatomy benchmarks, portable feature observation, identity
through movement and full off-machine neural rendering.

### Temporal guidance and articulated clips

[Short motion experiments](tools/neural/MOTION.md) exercise NEX temporal
schedules, attention memory, guided joint restarts, decoder feature
transfer, pixel and pose diagnostics and exact AVI replay. Open gates
include profile turns, finger articulation, appearance across occlusions,
independent Linux inference, duration, trained temporal models and
blind quality comparisons.

### Profile views and surface visibility

[Studio turns](tools/neural/profile-study/README.md) use an analytic 3D
head and per-view visibility in NEX. A manually calibrated shot exercises
both one-source and two-source neural guidance. Open gates include a
continuous pose estimate, a clean far-eye disappearance, ear and jaw
geometry, identity across seeds and views, and independent Linux inference.

### Low-memory inference and facial motion

[Surface study](tools/neural/surface-study/README.md) records full CPU
image inference inside a local ARM64 Linux container, independent FP64
checks and visibility-gated temporal guidance. Keep Linux on an external
host, profile recognition, finger anatomy and continuous measured pose
as separate open gates. The assistant request packer checks lossless
round trips for the installed template revision.

### Single-finger control and facial feature contrast

The [rig study](tools/neural/rig-study/README.md) tests three
constant-length links on one calibrated index finger, checks neighbouring
finger shape against a wrist control and records rejected turns from the
same latents. Paired requests must reconstruct the exact ordered jobs.
Open gates include retargeting to new hands, measured depth, occlusion
and contact, consistent eye and accessory appearance across subjects,
independent Linux inference and a trained temporal model.

### Five-chain hand motion and reusable facial trajectories

[Examples and negative controls](tools/neural/chord-study/README.md)
separate wrist motion, projected fingers, silhouette uncertainty, ear
detail and screen displacement. The shared decoder path must reject
unequal diffusion inputs and reproduce the control and an independent
take exactly. Outstanding work includes calibrated 3D pose, retargeting,
interactions, external CPU validation and general temporal synthesis.

### Layered motion, midpoint estimation and shared high-resolution windows

The [temporal study](tools/neural/temporal-study/README.md) checks ordered
motion fields, inverse map orientation, exact recovery of every source
RGB block mean, unchanged original frames and missing-frame errors against
four baselines. The learned selector only interpolates an existing shot.
Open gates include reliable object separation, physical occlusion, unseen
prompt and identity tests, improved detail retention, longer trained video
synthesis and an independent external Linux run.

### Depth and portrait continuity

The [portrait study](tools/neural/parallax-study/README.md) compares
clean and occluded landmarks, a zero-memory control, a separately diffused
eyelid pose, 24 held-out diffusion targets and checkpoint recovery. Gate
further work on unseen prompts and actors, recovery of fully hidden
surfaces, a stronger first interval, deformation under expression,
independent external Ubuntu execution and longer action sequences.

### Motion-compensated facial texture

[Steady portrait trial](tools/neural/STEADY.md) tracks temporal second
differences on the clean actor and the decoded composite, separately.
Preserve the original endpoints, marked blinks and masked foreground.
Test more expressions, identities and camera speeds before enabling the
pass by default. External Linux generation and independent visual
comparisons remain separate gates.

### Facial performance from short directions

[Timed smile trial](tools/neural/PERFORM.md) compares a geometric latent
edit with a late diffusion pass on two seeded actors. Track mouth width,
corner lift, motion timing, foreground leakage and failed detections in
the encoded movie. Preserve failed samples. Before generalizing, test
unseen faces and side views, coordinate the eyes with cheeks, and ask
independent viewers to compare equally timed clips without method labels.

### Reusable attention controls

[Transfer study](tools/neural/attention-study/README.md) uses one score
on three generated actors. Recheck motion at both eyes, cheeks and
mouth, compare the fixed camera controls blind, and retain the failed
takes. Next gates include profiles, larger turns, eye reflections,
spontaneous expression, identity in novel shots and external CPU inference.

### Cross-scene portrait continuity

[Three shots](tools/neural/continuity-study/README.md) retain a generated actor
through two fresh conditioned diffusions and a separate Cedar transfer.
The checks measure held-out landmark error, iris texture versus reflection
travel, hair displacement and deterministic replay. Remaining gates include
independent hosted inference, visual review, physically consistent relighting,
a larger range of poses and new casts without manual calibration.

### Two-person night scene and selective editing

[Encounter](tools/encounter/README.md) tests six programmed shots over 14 s.
The evidence covers two endings, a new cast pairing and setting, a bounded
silhouette repair, 280-frame pause/replay equality, separate stereo mixes
and a Linux CPU decode from trusted states. Run
`python3 tests/encounter_check.py "$NEX" --probe` on the study.
The next gates are an independent full render on hosted Ubuntu, larger
turns with disocclusion, consistent wardrobe, stable shared backgrounds
and blind review on held-out casts. Cross-backend decode, feature
correlation and command length measure different properties.

[Duet](tools/duet/README.md) places two generated actors in one shared
768 × 512 diffusion field. Three 160-frame takes exercise eye and cheek
controls, focus, lighting, sound, a reaction edit and a second cast.
Run `python3 tests/duet_check.py "$NEX" --probe`. The next gates are a
cold hosted CPU run with a verified interruption, blind expression tests
on new faces, gaze convergence and learned disocclusion on larger turns.
The actor motions remain programmed. The token comparison covers CLI
text only. The CPU replay starts from private states.

[Orbit](tools/orbit/README.md) tests a roughly 31° turn in each direction
over four shots. An SD 1.5 pass for each new side restores the occluded
material. The paired controls isolate geometry and gaze. Try
`python3 tests/orbit_check.py "$NEX" --probe`. The original cheek texture
test misses Nai at frame 158. Two other pairings, a moving neck and
shoulders, held-out observers and a cold hosted Ubuntu run remain open.
The 99-token score covers CLI input for a fixed delivery using o200k_base.

[Axis](tools/axis/README.md) adds an orthographic triangle kernel to the
hosted VM and tests moving neck, shoulders, gaze and two additional pairings.
The original turn set remains at 7/8. A separate light hold raises the
texture match count from 34 to 56 out of 65 decoded frames in one shot.
Next test moving lights on fresh sequences and identities, check the far
eye and hair silhouette with independent observers, validate a cold hosted
Linux build and port the raster to the self-hosted target. Run
`python3 tests/axis_check.py "$NEX" --probe` with FFmpeg.

[Faro](tools/beacon/README.md) tests a moving key, depth occlusion, iris
lag, still selection and synchronized music. Nai improves from 27 to 50
matches among 65 PNG frames. Inés falls from 46 to 39 in the held-out
setting. Measure the far iris, temple and jaw on new actors before
promotion. Verify the full Ubuntu job and resolve the one-sample
native AAC discrepancy while keeping the historical reference intact.
The optional nexscene build checks scalar traces on ARM64 and x86-64.

[Prisma](tools/prism/README.md) adds an opt-in eye and material pass,
paired PNG/MP4 diagnostics and targeted review of failed turns. Recheck
the lost matches at frames 148–150, 156–157 and 154–157 before promotion.
Require a fresh actor outside this tuning set, independent visual review,
cold Ubuntu evidence and the original strict audio checks. Port surface
mixing to NEX against the hosted per-pixel oracle.

### Eye optics across a turn

[Corneal refraction](tools/lumen/CORNEA.md) adds a hosted spherical cap
and a four-sample eye pass. Keep it opt-in. On the six existing takes,
15 of 48 gaze comparisons still regress. Require both eyes, stable return
motion and independent edge coverage, plus a fresh actor on Ubuntu.
Verify raw RGB across architectures separately from each workflow's
result. The two #201 relief replays differ from M4 on 1 and 12 frames.
Locate the first differing intermediate before changing the renderer.

The [emitter experiment](tools/lumen/EMISOR.md) adds finite reflected
lights and short stereo previews. The #202 replay preserved both eye
passes exactly but differed on 16 skin pixels across 15 frames. Source
RGB matched in seven views, projected fields differed in all seven.
Check the new NEX material filters and all 840 RGB frames against M4.
Retain the regular eye pass. The experimental lights recover edge
coverage but regress on 27 of 48 gaze comparisons against that control.

[Pose-matched shape continuity](tools/lumen/RASGOS.md) uses a fixed
first-shot gallery and all 60 open frames of the third shot. The latest
pass scores 352/360 on MP4 with the same take but 113/120 across the
two Nai renders, down from 116/120. Revisit transfer before promotion.

The [wet surface experiment](tools/lumen/PELICULA.md) separates the
travelling light and window shadows, then selects short review clips.
Keep it opt-in. MP4 transfer between Nai takes is 114/120 against a
116/120 control. Gaze regresses on 35/48 groups and on 6/8 for Iria,
an additional Ubuntu-generated actor. Preserve the recovered reflection
while separating the apparent pupil from highlight bias. Recheck return
motion, each individual miss and raw RGB across hosts.

The [camera rehearsal](tools/lumen/MIRADA.md) preserves stereo timing
across three looks. Corrected axes reach 118/120 across Nai's MP4 takes.
Keep the option experimental. Luz loses frames 153, 174 and 184 against
the control. Direct gaze still exposes a grey iris at high yaw. Check
the visible iris and near lid on each actor before tuning gaze strength.

[Timed looks](tools/lumen/MIRADA.md#partitura) bind partial gaze and reflected light to
audio and shot boundaries. Review before export. The current accent anticipates
the sound, and the 65% reflection is subtle on two of three actors. Check other
poses, the frozen regression suite and host parity before enabling it by default.

[Blink contact](tools/lumen/MIRADA.md#cierres) is opt-in. Match all 280
control frames and the 15 new blink hashes on both hosts. Address Iria's
second fold, Inés's exposed lower iris and Ciro's straight release. Repeat
blinded evaluation on other shot timings before considering promotion.

[Bundled night take](tools/lumen/MIRADA.md#prueba-sin-descargar-modelos) uses
eleven pinned inputs from run 50574183579. Compare the lossless sheet with
both full RGB takes and retain every independent eye and sound check. A
separate penumbra pilot won 7 of 9 development pairs and 6 of 9 held-out
pairs in two blind synthetic reviews of still sequences. It lost all three
pairs for Luz, failing the per-actor criterion. Keep it out of the renderer.
Check the duplicate lash on Nai and the flash on reopening before another
blind test with a new motion path and new actors.

[Reverse angle](tools/lumen/MIRADA.md#plano-y-contraplano) isolates the two
performers and their light fits on one timeline. Keep both independent RGB
passes and all six stereo excerpts as controls. Compare the Ubuntu run to
the Mac before promotion. Correct the pale full closure in Iria 70 and
lateral hair stretching in Eli 142. A shutter study won 3 of 9 blinded
development pairs and a narrower variant won 6 of 9, below the 7 of 9
criterion. Neither won a single Iria pair. Both remain outside this beta.
