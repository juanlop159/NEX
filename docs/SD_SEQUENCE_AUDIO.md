# Physical sequence soundtracks (experimental)

This portable Creator lane replaces optional silent WAV tracks with NEX
modal synthesis. No samples, external sound model, or Python production
audio. The default without audio fields remains the same silent stereo
48 kHz track. Batch and frame-recovery finalization call the same renderer.

## Sample-exact modal events

Set audio_fps equal to the chosen sequence FPS (4..60, must divide 48000).
The audio track length is exactly frames * 48000 / fps, with at most
120 video frames and ten seconds. Use audio_events (0..32 rows).
Each row has ten **integer** fields:

| Index | Field | Range / unit |
|---|---|---|
| 0 | Start | sample index from zero |
| 1 | Duration | samples, at least 2, end within track |
| 2 | Fundamental | 20,000..12,000,000 millihertz |
| 3 | Amplitude | 0..32767 Q15, digital not calibrated SPL |
| 4 | Pan | -256..256 Q8, constant power |
| 5 | Stiffness B | 0..20,000 parts per million |
| 6 | Damping | 100..100,000 milli reciprocal seconds |
| 7 | Mode limit | 1..32 |
| 8 | Strike position | 1..255 Q8 fraction of string |
| 9 | Contact duration | 50..10,000 microseconds |

Partial frequency is f1*k*sqrt((1+B*k*k)/(1+B)). Modes at or above
21.6 kHz are excluded. The amplitude includes the strike-position
sine and a Gaussian contact-duration rolloff. The damped oscillator
uses a second-order recurrence in NEX, with attack/release endpoints
at zero. The independent Python oracle evaluates the closed-form
exponential/sine expression. Total active mode-samples <=2,000,000.
The final stereo master scales down only when its peak exceeds 0.95;
this is a sample-peak policy, not a true-peak or loudness standard.

## Design by material and target pitch

Alternatively use audio_string_designs instead of audio_events, never
both. Each row has 15 integer fields:

    [start, duration, length_um, diameter_um, density_kg_m3,
     young_mpa, tension_mn, target_mhz, hammer_mass_mg,
     contact_stiffness_n_m, amp_q15, pan_q8, damping_milli,
     mode_limit, position_q8]

Specify either tension_mn or target_mhz as positive, with the other
zero. The uniform circular fixed-end wire model computes area A,
linear density mu, second moment I, bending term P = pi^2 E I / L^2,
B = P/T, and f1 = sqrt((T+P)/mu)/(2 L). The inverse solve is
T = 4 mu L^2 f1^2 - P, quantized to millinewtons. The contact time
is pi*sqrt(mass/contact_stiffness), quantized to microseconds. The
resolved event and unrounded design state are inspectable; quantized
pitch and B are what the synthesizer actually uses. No assertion that
a material can safely withstand the computed stress; no breaking
strength or measured instrument response model. This is a simplified
simulation of uniform wire and impact, not a faithful piano soundboard,
coupled bridge, nonlinear hammer or bowed-string model.

## Optional room

audio_room_taps is a list of 1..8 [delay_samples, signed_gain_q15,
exchange_channels] rows with strictly increasing delays up to 24,000
samples, below track length; exchange is 0 or 1. Absolute gains sum
to at most 32767, each is nonzero and at most 16384 in magnitude.
Work is bounded to 2,000,000 stereo sample pairs. Feed-forward taps
read only the original dry track; no feedback and no inferred room
geometry. Tail beyond the video end is not rendered. A common master
peak policy runs after reflections.

## Author, synthesize and validate

Copy examples/creator/physical-audio-plan.json as audio-plan.json in
an empty working directory.

    nex run "$NEX_ROOT/tools/creator_audio_plan.nex" -1
    nex run "$NEX_ROOT/tools/creator_audio_plan.nex" 0

Mode -1 prints the bounded plan without writing audio; mode 0 writes
resonance.wav and the same plan. Copy the same example as
string-design.json for the independent physical authoring tool:

    nex run "$NEX_ROOT/tools/creator_string_design.nex"

For a combined sequence use
examples/creator/sd15-transition-physical-audio.json and the existing
verified SD1.5/CLIP/TAESD checkpoint setup. Batch preflight -2 and
finalize 4 must receive the specified audio_fps (12 in the example).
The complete soundtrack specification is part of the durable job;
a changed room or note rejects resume. The host verifier compares
every PCM value to an independent analytic reference (one LSB
quantization tolerance) and the AVI audio packets byte-for-byte with
the validated WAV. This is not a JPEG pixel equality assertion.
Legacy jobs without audio must still produce exactly zero PCM.

    python3 tests/sd15_sequence_audio_check.py bin/nex-linux-amd64
    python3 tests/sd15_batch_audit_check.py
    python3 tests/sd15_batch_evidence_check.py
    python3 tests/sd15_sequence_resume_check.py bin/nex-linux-amd64

The standalone regression accepts --standalone-only to test the
isolated audio modules and the real AVI mux. It uses synthetic RGB
fixtures, not pretrained video. Python is validation/driver only.
The legacy NEX JSON parser represents booleans and null as numbers;
strict host admission rejects aliases. No real-world instrument
accuracy, frontier video quality, or hardware acceleration claim.
Full integrated conformance and original-weight media remain gates.


## Extended resonant score authoring

The later resonant-score candidate extends this base contract with
explicit damped body modes or a material-derived ideal plate, and
beat-tick scores with optional tempo maps and material voices.
See [SD_RESONANT_SCORE.md](SD_RESONANT_SCORE.md) for the exact job
fields, independent validation, and limitations. These optional stages
run before room reflections; they do not replace the original modal
strike or change silent-job defaults.
