# Acoustic body and musical score authoring (experimental)

This child of physical sequence audio retains the original modal strike
renderer, stereo PCM48k, optional room, legacy silent default and the
same frame-recovery identity. It adds bounded resonant body coloration,
ideal thin-plate material modes, equal-tempered note scores and a
piecewise musical clock. The physical wave generation is NEX; Python is
an independent reference, test and benchmark driver.

## Body response

Optionally supply one of audio_body_modes or audio_plate_modes.
An explicit body row is:

    [frequency_mhz, amplitude_decay_milli_per_second, gain_q15, exchange]

One to eight modes; frequency 20..12000 Hz, amplitude decay 0.1..100
per second, signed nonzero gain at most 16384 in magnitude, stereo
exchange 0/1. Sum of absolute gains <=32767, and number of modes times
sample pairs <=2,000,000. At 48 kHz the pole is
r exp(i theta), r=exp(-decay/48000), theta=2 pi f/48000. The wet
impulse response of each mode is g(1-r)r^n cos(n theta), n>=0.
The feed-forward dry+wet mix reads the original dry source for every
mode and is stable because r<1; its absolute impulse sum is bounded
by |g|. The body is applied before room reflection taps and the common
sample-peak limiter. This is not reciprocal string/bridge coupling,
a spatial radiation simulation, or measured instrument fidelity.

A plate row is:

    [width_um,height_um,thickness_um,density_kg_m3,young_mpa,
     poisson_q10000,m,n,damping_milli,gain_q15,exchange]

For a simply supported, thin, uniform isotropic rectangular plate,
D=E h^3/(12(1-nu^2)), and f_mn=(pi/2)sqrt(D/(rho h))[(m/a)^2+(n/b)^2].
The mode indices are 1..16. Thickness and spatial wavelength bounds
are checked; derived frequencies are quantized to millihertz and
must satisfy the body admission limits. The user supplies damping and
gain; these are not derived from measured wood anisotropy. The ideal
plate is an authoring approximation, not a real piano soundboard.

Copy examples/creator/acoustic-body-plan.json as body-plan.json, then
run nex run tools/creator_body_plan.nex from that working directory
using the full source path. This reports the resolved mode list and
work without allocating audio or requiring neural checkpoints.

## Musical scores

Choose exactly one of audio_events, audio_string_designs, audio_score,
or audio_string_score. The two score forms use audio_ticks_per_beat
(24..9600) and either audio_tempo_milli (20,000..400,000 milli-BPM)
or audio_tempo_map. The optional audio_tuning_mhz is the reference A4
(400,000..480,000, default 440,000). Use integer fields.

Direct note row:

    [start_tick,duration_tick,note,cents,amp_q15,pan_q8,B_ppm,
     damping_milli,mode_limit,position_q8,contact_us]

Physical string note row:

    [start_tick,duration_tick,note,cents,length_um,diameter_um,
     density_kg_m3,young_mpa,hammer_mass_mg,contact_stiffness_n_m,
     amp_q15,pan_q8,damping_milli,mode_limit,position_q8]

The physical note derives its target frequency and inverse string
tension with the existing uniform-wire model. Equal-tempered pitch
is A4*2^((note-69+cents/100)/12), quantized to millihertz. Note
numbers 0..127, cents -100..100, subject to the event frequency and
physical admission constraints. There are at most 32 notes; overlapping
notes are polyphonic, and all events must fit the video duration.

The tempo map consists of 1..32 [tick,microseconds_per_beat] keys,
first at tick zero, increasing strictly, tick <=480000 and tempo
150000..3000000 us per beat. For a segment, samples = ticks*us*6/(125*tpq).
NEX accumulates integer numerators with the common denominator before
rounding each absolute boundary. It does not round each note or each
segment's duration independently. The note duration is the difference
of its two rounded boundaries. This prevents cumulative rounding drift;
a note crossing a tempo key uses both segment tempos. The map is
piecewise constant, not continuous tempo interpolation.

Copy examples/creator/physical-score-plan.json as score-plan.json and
audio-plan.json. From the isolated working directory:

    nex run "$NEX_ROOT/tools/creator_score_plan.nex"
    nex run "$NEX_ROOT/tools/creator_audio_plan.nex" -1
    nex run "$NEX_ROOT/tools/creator_audio_plan.nex" 0

The first prints the exact resolved events; the second preflights the
entire sound pipeline, and the third writes resonance.wav. The
two-second example is an original four-note phrase. Its body, room,
clock, tuning and physical events are retained in the manifest and
durable job identity. The SD15 example uses the same audio path in
sequence batch/finalize. A modified tempo or body refuses resume,
even if the original image pixels would be unchanged.

## Performance evidence and gates

Precompute strike envelopes once per note, rather than once per mode.
No change in oscillator recurrence, per-mode sum order or arithmetic
in the envelope. This adds an event-length array, at most 480000
logical FP64 values. Measure with a shared binary and exact source
roots using tests/sd15_audio_ab.py --nex ... --reference ... --candidate
... --job ... --out ... --pairs 5. Every run is fresh; alternating
pair order, immutable source and executable digests, independent PCM
verification and exact WAV equality are mandatory. This measures
complete hosted render process wall time, not just a kernel.

    python3 tests/sd15_audio_body_check.py bin/nex-linux-amd64
    python3 tests/sd15_audio_score_check.py bin/nex-linux-amd64
    python3 tests/sd15_audio_tempo_check.py bin/nex-linux-amd64
    python3 tests/sd15_audio_ab_check.py
    python3 tests/sd15_sequence_audio_check.py bin/nex-linux-amd64

Use bin/nex-darwin-arm64 on physical Apple Silicon. Also run historical
full test.sh, batch audit/evidence, recovery, native and full CI.
The body oracle includes independent analytic convolution; the tempo
oracle uses Fraction integration; the audio oracle checks quantized PCM
and the AVI mux validates exact bytes. Isolated execution with a frozen
CI binary is not a full clean build or pretrained sequence result.
No claim of actual piano fidelity, measured soundboard properties, or
frontier generative audio quality. Legacy JSON numeric/boolean aliases
remain a language limitation; strict host validation rejects them.
