# Resonant body and musical score (experimental)

This extends physical sequence audio with a causal, linear body response
and an integer-timed musical score compiler. All audio production remains
NEX. It is a simplified feed-forward model, not a reciprocal coupled
string/bridge/soundboard solver or a measured piano.

## Body response

Optional audio_body_modes is an array of 1..8 rows:
[frequency_mHz, T60_ms, signed_gain_q15, exchange_channels].
Frequency 20..21600 Hz; decay time 10..10000 ms; gain nonzero and at
most 16384 magnitude; sum of absolute gains <=32767; exchange 0 or 1.
The mode impulse at sample n>=1 is

    h[n] = g*(1-r)*r^(n-1)*sin(n*theta)
    r = exp(-ln(1000)/(48*T60_ms))
    theta = 2*pi*frequency_Hz/48000

h[0]=0. The pole magnitude is less than one and the absolute impulse
sum is bounded by |g|. The NEX second-order recurrence uses each
original dry channel as input (optionally exchanged); the independent
oracle uses a complex first-order state and a direct convolution
test. Wet response is added to dry, then optional early reflections,
then the common sample-peak limiter. T60 is the modal envelope decay,
not a measurement of room reverberation. Tail outside the track is
cropped. Maximum body work is 2,000,000 stereo sample pairs.

## Physical plate

Instead of explicit audio_body_modes specify audio_plate_design:

    [length_um,width_um,thickness_um,density_kg_m3,young_mpa,
     poisson_q15,nx,ny,excite_x_q8,excite_y_q8,listen_x_q8,
     listen_y_q8,t60_ms,gain_q15,exchange_channels]

This is an ideal uniform isotropic simply supported thin plate.
Thickness <= shortest side/20, dimensions 0.1..3 m, thickness
1..50 mm, density 100..22000, Young's modulus 100..500000 MPa,
Poisson ratio 0..16000/32767. nx*ny <=8, positions 1..255.
Modal frequencies follow the plate eigenvalues with flexural rigidity
D=Eh^3/[12(1-nu^2)] and surface density rho*h.
Source and receiver are projected on the sine mode shape; gain is
divided by the requested grid size before Q15 quantization. Zero
coupling and out-of-band modes are omitted; no admissible mode fails.
The job manifest retains the integer resolved mode bank. The
standalone creator_plate_design.nex reads plate-design.json and reports
unrounded frequencies and mechanical parameters. It does not allocate PCM.

## Score

audio_score is a third mutually exclusive source (instead of
audio_events or audio_string_designs):

    [ppq, tempo_us_per_quarter, a4_mHz, voices, notes, optional_tempo_keys]

PPQ 24..960, initial tempo 100000..3000000 us/quarter, tuning
400000..480000 mHz. A note is
[start_tick,end_tick,midi_note,velocity,voice_index]; velocity 1..127,
zero-based voice index, note 0..127 subject to admitted frequency.
At most eight voices and 32 notes, all note ends inside track.
Velocity scales amplitude quadratically. A seven-field voice is
[amp_q15,pan_q8,B_ppm,damping_milli,modes,strike_q8,contact_us].
An eleven-field material voice is
[length_um,diameter_um,density,young_mpa,hammer_mass_mg,
contact_stiffness_n_m,amp_q15,pan_q8,damping_milli,modes,strike_q8].
Material voices retune the ideal wire to each note's target, using
the existing millinewton and millihertz quantization. This does not
simulate real piano key geometry, hammer mechanics or pitch stretch.
Tempo keys are [absolute_tick,us_per_quarter], at most 32, starting
at tick 0 with the initial tempo, strictly increasing. The clock sums
integer interval numerators, then rounds each absolute note boundary
once to nearest sample (ties upward). No MIDI library or external samples.
The creator_score_plan.nex tool reads score-plan.json and produces
explicit integer events without synthesizing any sound.

## Reproduce

Use examples/creator/score-plate-audio.json as audio-plan.json or
score-plan.json (also as plate-design.json for plate inspection).

    nex run "$NEX_ROOT/tools/creator_score_plan.nex"
    nex run "$NEX_ROOT/tools/creator_plate_design.nex"
    nex run "$NEX_ROOT/tools/creator_audio_plan.nex" -1
    nex run "$NEX_ROOT/tools/creator_audio_plan.nex" 0

The video example sd15-transition-score-plate.json retains the same
duration and can use the portable Creator batch or recovery pipeline.
The whole score, tempo and plate identity is retained in recovery;
the original frame source equivalence is unchanged by soundtrack.
Host verification rejects absent, mismatched or aliased resolved
integer fields. Legacy silence and explicit audio contracts remain.

## Gates and limitations

Run tests/sd15_audio_body_check.py, sd15_audio_plate_check.py,
sd15_audio_score_check.py and sd15_audio_composition_check.py against
the exact clean build; also run prior audio, audit, evidence, recovery
and complete conformance. Local isolated runtime checks verified
material/tempo/plate composition on both hosted routes, exact WAV
equality with resolved explicit events/modes, and exact PCM bytes
in a real AVI with synthetic pixels. Full exact build, CI, all new
registered tests and actual original-weight audiovisual generation
are separate pending gates. No measured fidelity or speed claim.
