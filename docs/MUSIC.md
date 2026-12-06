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

## How it is tested

- `tests/music.nex`: 164 checks (every MIDI note round trips in both spellings, the circle of fifths, exact durations, chord identification).
- `tests/score.nex`: 88 checks on timing, key signatures, accidentals, ties, dynamics, hairpins, articulations, pickups, parts; a tempo ramp is compared with a numerical integration.
- `tests/score_check.py`: 23 malformed scores, each refused with its message.
- `tests/studio_voice_check.py`: the pitch of every voice in five registers, measured by FFT independently of the synthesis. Worst error in the recorded run: 0.00 to 0.01 cents for the oscillator and string voices, 3.13 cents for the piano (its stiffness).
- `tests/score_render.nex`: notes start where the score says, dynamics and gain are the stated decibels, pan is constant power.
- Mutating the libraries by hand makes these fail; the survivors found while writing them led to stronger tests, and the tests found a real defect (a key that does not exist was read as C major).

## What this is not (yet)

- **No analysis of recordings.** NEX does not yet estimate the tempo, meter or key of an audio file. `audio_onsets` and `audio_bands` (see `docs/STUDIO.md`) are the measurements such an analysis will stand on.
- **No style recognition.** Ballad, waltz, swing or the 12-beat flamenco compás can be *written* (meter, tempo, accents, the phrygian dominant scale) but nothing here recognises a genre.
- No repeats, voltas, grace notes, ornaments, lyrics, clefs or engraving; no MusicXML or MIDI file import or export.
- Equal temperament only. The voices are simple models; they are in tune and deterministic, not a sample library.
