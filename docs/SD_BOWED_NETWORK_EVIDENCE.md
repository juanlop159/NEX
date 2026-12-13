# Isolated bowed network evidence

Verified Linux AMD64 NEX 0.0.18 (NEXBC1), frozen artifact 16617547341.
Executable SHA-256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.

All new NEX source and test blobs used in the local runs were checked
with git hash-object against GitHub. Existing local factor, network,
energy, render and JSON sources also matched their Git blobs. The
independent network oracle dependency was a local transcription of
the existing full-state solver (different file hash; not a complete
clean checkout).

PASS host bow: 12 cases, 544 steps, 7 refusals.
PASS run and interpret: 1088 trajectory steps, 14 refusals, maximum
mixed-unit absolute difference 3.2492064594435988e-13.
PASS host bristle: 15 cases, 736 steps, 10 refusals.
PASS run and interpret: 1472 trajectory steps, 20 refusals, maximum
mixed-unit absolute difference 1.5383527784962325e-13.

PASS both independent PCM/ledger suites in both routes, each with
four invalid render refusals. Both 960-sample stereo WAV fixtures
matched byte-for-byte across run and interpret. Each independent PCM
oracle allows one signed PCM LSB (existing convention).

Ideal Coulomb WAV SHA-256:
09cad5f612d498ebe0530ce41895b175e26ec976b91114282b63235ad45228e3.
For the 960-step fixture, initial energy zero; final energy
1.2501569887834585e-05 J; external work 0.001415110334604117 J;
network loss 2.6735228968591865e-06 J; friction loss
0.001399935241819411 J; 78 stick steps; peak absolute force 0.8 N.

Compliant WAV SHA-256:
5132f4af347336a072c86a748ec8725f857b4fa36254af0f1340e5db92f4c78b.
For the separate 960-step release/reversal fixture, initial energy
zero; final energy 4.3363888824228585e-05 J; external work
0.0011193856266330118 J; network loss 4.481475720953851e-06 J;
plastic loss 0.0010644811542390522 J; numerical loss
7.059107848776877e-06 J; 61 elastic stick steps; peak absolute
force 0.8 N; stored contact energy 3.2e-06 J.

The schedules differ: these numbers do not establish an A/B acoustic
quality or performance advantage. The isolated tests used exact new
source blobs with a previous verified runtime, not a clean build of
the PR or an Apple Silicon conformance pass. Full parent and exact-SHA
CI remains required. No measured violin fidelity or real-time claim.
