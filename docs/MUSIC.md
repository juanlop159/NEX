# Music

NEX reads and writes music the way a musician does: a time signature, a key signature, note values, ties, dynamics, tempo. A score is data, and it is **checked like a program**: a bar that does not add up to its time signature is refused before a sound is made.

```
score: bar 1 of melody holds 5 quarter notes but 4/4 needs 4 quarter notes
```

Three libraries, all written in NEX: `lib/music.nex` (theory), `lib/score.nex` (sheet music), `lib/score_render.nex` (performance). The instrument voices are host kernels (`audio_voice`), like the rest of STUDIO.

## Theory (`lib/music.nex`)

- **Pitch**: scientific names to MIDI numbers and back (`mu_midi("F#4")` is 66, `mu_name(61, 1)` is `Db4`), double sharps and flats, frequency in equal temperament with any A4 (`mu_freq`), intervals in cents.
- **Scales and modes**: major, the three minors, dorian, phrygian, lydian, mixolydian, locrian, phrygian dominant (the flamenco scale), pentatonics, blues, whole tone, chromatic. `mu_scale_pitch(tonic, mode, degree)` walks a scale across octaves.
- **Key signatures**: `mu_fifths("Eb", "major")` is -3; the seven modes of one scale share a signature; `mu_signature_letters` gives the sharps or flats in their written order.
- **Durations are exact**: 960 ticks per quarter note, integers only. `w h q e s t x` from whole to sixty-fourth, `.` dotted, `..` double dotted, `e3` a triplet eighth, `q5` a quintuplet quarter. Three triplet eighths are exactly one quarter.
- **Meters**: `mu_bar_ticks(6, 8)`; compound meters count their beats in dotted quarters (`mu_beats(6, 8)` is 2).
- **Chords**: 18 qualities built (`mu_chord`) and recognised from any set of pitches, with inversions: `G7/B`. The bass note decides between readings that share the same notes (Bm7b5 and Dm6).

## Sheet music (`lib/score.nex`)

```json
{"title": "Ode", "tempo": {"bpm": 108, "unit": "q"}, "meter": [4, 4], "key": "D major",
 "parts": [{"name": "melody", "voice": "piano",
   "measures": ["mf F4:q F4:q G4:q A4:q", "A4:q G4:q F4:q E4:q",
                "D4:q D4:q E4:q F4:q", "F4:q. E4:e E4:h"]}],
 "tempo_map": [{"bar": 4, "bpm": 108, "ramp_to": 80}]}
```

| Written | Meaning |
|---|---|
| `F4:q` | a quarter note; in D major the plain `F4` sounds F sharp, as on paper |
| `Fn4:q`, `Bb3:e.`, `C#5:h` | an accidental holds for the rest of the bar on that line and octave |
| `r:q` | a rest |
| `C4+E4+G4:h` | a chord |
| `C4:h~ C4:q` | a tie (also across a barline) |
| `C4:q!` `C4:q^` `C4:q_` | staccato, accent, tenuto |
| `( ... )` | a slur |
| `ppp pp p mp mf f ff fff` | dynamics |
| `<` `>` | crescendo, diminuendo: linear in time up to the next dynamic |
| `"pickup": true` | the first bar may be short (anacrusis) |
| `"tempo_map"` | tempo changes by bar; `ramp_to` glides to a new tempo across the bar (ritardando, accelerando) |

Tempo ramps are integrated exactly (bpm linear in the beat), not stepped. A beat can be any note value (`"unit": "q."` for 6/8).

What is refused, with a message that says where: a bar too long or too short, a tie to another pitch, to a rest or to nothing, an unknown key or mode, a meter that cannot be written, an unknown duration or pitch, parts of different lengths, a pickup that is a whole bar.

## Performance (`lib/score_render.nex`)

`sc_render(score, rate)` returns stereo samples. Each part chooses a voice (`sine`, `pluck`, `pad`, `bell`, `bass`, `piano`), a gain in dB and a pan. Dynamics become loudness in one place: 0.35 dB per velocity step, so `mf` to `f` is 5.6 dB and `pp` to `ff` is 27.65 dB. `"a4"` sets the tuning.

The voices are models, not recordings: a Karplus-Strong string with fractional delay, a stiff-string piano (its partials are sharp by design, as on a real piano), an inharmonic bell, a chorused pad. Every voice is normalised so its loudest sample is exactly the amplitude asked for.

## Listening (`lib/listen.nex`)

![PLATE 009](../assets/plate-009.png)

*PLATE 009 is drawn by [`art/sketch/plate9.nex`](../art/sketch/plate9.nex): every piece on it is rendered from a score while the sheet is drawn, written as WAV, and read back by the listening functions; `tests/plate9_art.py` measures them again with numpy. Row 6 of the table is a miss, shown as one.*

The other direction: from sound to what a musician would write down. `li_analyse(samples, rate)` measures a stereo recording and returns tempo, beats per bar, key and swing, each with a strength beside it.

| Call | Meaning |
|---|---|
| `audio_flux(s, rate, hop)` | Host kernel. Onset strength, one value per 2048-sample frame: how much the spectrum grew since the frame before. |
| `audio_chroma(s, rate, hop, a4)` | Host kernel. Energy of each of the 12 pitch classes (0 = C) in an 8192-sample frame, from C2 to C7. |
| `li_tempo(flux, rate, hop)` | `[bpm, strength]`. The beat is a period at which the onsets repeat (it or its bars), whose grid is actually played on every beat, preferred near 120 bpm. |
| `li_tempo_term(bpm)` | The Italian word: largo, adagio, andante, moderato, allegro, vivace, presto. |
| `li_meter(flux, rate, hop, bpm)` | `[beats, strength]`: 2, 3 or 4 by how the strong and weak beats repeat; 0 when the beats are all alike. |
| `li_key(chroma)` / `li_key_name(key, flats)` | `[tonic, mode, correlation, runner_up]`: the 24 major and minor keys compared with Krumhansl and Kessler's ratings, with each note's overtones counted in. |
| `li_swing(flux, rate, hop, bpm)` | `[ratio, strength]`: where the note between two beats falls. 0.5 is straight, 0.667 is triplet swing. |
| `li_levels(env, parts, floor_db)` / `li_mark(db, ref_db, ref_mark)` | Loudness of each stretch, and its dynamic mark **relative to one passage you name** (a recording does not say how loud forte was). |
| `li_first_beat`, `li_beat_strengths`, `li_beat_profile`, `li_occupancy` | The beat grid itself, for pictures that move with it. |

**How well it does, measured.** `python3 tests/listen_check.py --survey 60 SEED` writes 60 random pieces with numpy (an instrument NEX does not have: six harmonics, exponential decay; 60 to 180 bpm; 2, 3 or 4 beats; all 24 keys; three in ten swung) and counts right answers. Four seeds, 240 pieces, on the run recorded here:

| Right answers of 60 | seed 2026 | seed 7 | seed 99 | seed 314 |
|---|---|---|---|---|
| Key | 60 | 60 | 60 | 60 |
| Tempo within 1 percent | 57 | 56 | 53 | 55 |
| Tempo, counting half or double as right | 60 | 60 | 60 | 60 |
| Beats per bar | 57 | 58 | 55 | 56 |
| Swing (present and at 2/3, or absent) | 57 | 56 | 53 | 55 |

Every tempo miss, on all four seeds, is a piece at 165 bpm or faster read at exactly half its written tempo: the preference for tempos near 120 decides between a period and its double, and above about 170 the half is the nearer one. The metre and swing misses are those same pieces (at half tempo the weak beat sits where a swung note would be).

How much these numbers can be trusted: seeds 2026, 7 and 99 were used to find defects while the method was written (each exposed one: a triplet grid taken for the beat, a grid that drifted off its notes, a bar missed by one frame), so they are not held out. Seed 314 was run once, after the method was frozen. All of it is synthetic; real recordings will do worse.

For key the method was chosen on 96 cadences (four instruments) and then run once on 96 pieces of a different texture (broken chords, other progressions): 92 of 96, the four misses all on the plucked string, read as the key a third above.

**Limits.** Synthetic pieces only: no recording of a real instrument, a voice, drums or a mix has been measured. Tempo can be read at half or double. Metre is 2, 3 or 4 only (no 6/8 against 3/4, no 5 or 7, no flamenco compás of 12). Major and minor keys only (a piece in a mode is read as its nearest key). One tempo and one key per piece: no ritardando, no modulation. Swing is read against whichever note the beat grid locks onto: a swung piece of notes all at the same loudness read 0.35 (the off-beat note taken for the beat, short note first) until a bass note accented beat one, then 0.67; accents in the sound are what make the grid land on the beat. The first onset of a recording is never counted (the flux of the first frame is 0), so the grid starts at the second beat. Style names (ballad, waltz, swing, flamenco) are not given: the measurements they would be built from are tempo, metre and swing ratio.

## How it is tested

- `tests/music.nex`: 164 checks (every MIDI note round trips in both spellings, the circle of fifths, exact durations, chord identification).
- `tests/score.nex`: 88 checks on timing, key signatures, accidentals, ties, dynamics, hairpins, articulations, pickups, parts; a tempo ramp is compared with a numerical integration.
- `tests/score_check.py`: 23 malformed scores, each refused with its message.
- `tests/studio_voice_check.py`: the pitch of every voice in five registers, measured by FFT independently of the synthesis. Worst error in the recorded run: 0.00 to 0.01 cents for the oscillator and string voices, 3.13 cents for the piano (its stiffness).
- `tests/score_render.nex`: notes start where the score says, dynamics and gain are the stated decibels, pan is constant power.
- Mutating the libraries by hand makes these fail; the survivors found while writing them led to stronger tests, and the tests found a real defect (a key that does not exist was read as C major).

- Listening: the two kernels equal numpy to 1e-9 on random audio and an analytic spectrum to 1e-6 (`tests/listen_check.py`, `tests/listen.nex`); tempo, metre, key, swing and dynamics are checked on pieces rendered from scores (157 checks) and on five pieces synthesised by numpy. 47 mutations of the kernels and of every rule in the library were tried and the survivors led to new checks (a slow swell is not a metre, accents thrown at random are not a metre, a three- and a four-beat clip, a waltz with a heavy first beat). Two still survive: a half-bin shift of both peaks of the swing profile, which changes nothing, and removing the guard that keeps the tempo refinement off weak repeats, which left a survey of 60 independent pieces exactly as it was; the guard stays because it is reasoned, and is recorded here as unmeasured. The independent pieces found defects the score-rendered ones had not: a tempo that drifted, a metre read from a slow swell, a "swing" that was the rise of the next beat, a beat counted in the dying tail, a triplet grid taken for the beat.

## What this is not (yet)

- **No style recognition.** Ballad, waltz, swing or the 12-beat flamenco compás can be *written* (meter, tempo, accents, the phrygian dominant scale) but nothing here recognises a genre.
- No repeats, voltas, grace notes, ornaments, lyrics, clefs or engraving; no MusicXML or MIDI file import or export.
- Equal temperament only. The voices are simple models; they are in tune and deterministic, not a sample library.
