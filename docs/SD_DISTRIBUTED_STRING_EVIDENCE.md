# Isolated distributed string validation

Runtime: frozen Linux AMD64 NEX 0.0.18, bytecode NEXBC1,
artifact 16617547341. The local executable SHA-256 was checked:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Local sources were reconstructed from the GitHub text and selected
critical blob hashes explicitly checked against the branch. The full
clean checkout was not used. In particular, the earlier AVI helper
was a local transcription of the prior PR's helper.

Actual isolated NEX run and interpret results (not mathematical
transcriptions alone):

| Suite | Trajectory steps | Values compared | Invalid inputs rejected | Max absolute mixed-unit difference |
| --- | ---: | ---: | ---: | ---: |
| Uniform grid | 1024 | 24086 | 20 | 3.8150363944333687e-18 |
| External force | 640 | 27786 | 20 | 5.5511151231257827e-17 |
| Bridge | 768 | 18188 | 18 | 2.7755575615628914e-16 |
| Hammer | 768 | 18956 | 18 | 1.5931700403370996e-14 |
| Ideal bow | 768 | 20492 | 18 | 1.3045120539345589e-14 |
| Compliant bow | 1024 | 27664 | 24 | 2.9420910152566648e-15 |
| Stiff string | 768 | 20772 | 10 | 2.9558577807620168e-12 |
| Total | 5760 | 157944 | 128 | |

The grid and stiff oracles use independent sine-basis diagonalization.
The bridge/contact oracles assemble dense spatial stiffness and force
responses and independently solve the scalar contact laws. Five-grid
continuum/lattice tuning diagnostic also passed the independent arcsine
oracle and exact run/interpret output parity. The reported absolute
differences combine different physical units; they are not relative
errors or claims of continuum accuracy.

An initially retreating hammer fixture was corrected to be separated at
both time levels. A compliant bow fixture was corrected to exercise
plastic slip explicitly with a low force cap. All seven final trajectory
suites passed after those fixture corrections.

Actual direct 480-sample/channel WAV fixtures matched byte-for-byte
between run and interpret:

- Forced string: 62277c52341bfe2cc19cccc79367ce963ac1f35e25eef35a8ac3fc82ff9accfd
- Bridge: 1055be82f35a4ff7f432707a7433280a7551c6713fc2cabf5067807ddebdb831
- Hammer: f727f2de41af7d8511501e4714c21486c3ade835545cd192749ea8596937a96d
- Ideal bow: 285e92de47835a13cdeca1f864358e4cb75523751612e5c9bda255866ff475e7
- Compliant bow: e45bee39902a2aa0599fec576cfd8d2c2b040c10bdcfec4e95a4295adf406294

For the bridge fixture, final body energy was 5.063017796400793e-7 J.
Initial total energy 4.158017907230073e-6 J; final total energy
4.106251920533608e-6 J; loss 5.176598669656573e-8 J.
For the hammer fixture, initial hammer velocity 0.5 m/s, final
-0.4886433189101539 m/s, maximum contact force 0.9661131956612925 N.
These parameters are illustrative, not measured instrument data.

Focused stiff-string soundtrack test: run and interpret produced
identical 2400-sample/channel stereo WAVs; SHA-256
c1091cc866049139a8a7e1329a78e6864477ff7035d24a55548e2cd466c0df3d.
The actual NEX movie command produced a 3-frame, 60 fps AVI. A
RIFF packet parser verified the alternating video/audio packets and
exact preservation of all 9600 PCM bytes. The full sequence runner
(with repeated renders and zero-rigidity comparison) exceeded the
local 40-second command deadline; only the focused case is claimed.
Additional checked-in independent PCM/ledger suites have not been
run to completion locally. Full CI, clean build, native backend and
Apple Silicon conformance remain pending.

No branch changes to main, Codex Vision, default dispatch, historical
goldens or tolerances. No claim of calibrated sound, real-time
throughput, or frontier model equivalence.
