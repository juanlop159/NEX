# Learned appearance confidence evidence

Parent #95 3e7a8f8a1e135919114e2656f3cf5697ff68e6d2.
Frozen Linux AMD64 NEX 0.0.18 executable SHA256:
a48048af581df4ee5e9f3c3848866ceb00cb98923ffca4d0b44ad508ff559e86.
Archive checksum verified; local reconstructed source, not clean build.
Ten new NEX source blobs matched remote GitHub; parent geometry and
appearance source checked by blob hash, st_grid matched after restoring
its header comment.

Actual 128-update run on 119 training and 118 held supported samples:

    method                 train MSE           held MSE
    candidate              .002616323700779    .003668394569572
    half blend             .003615255936107    .004661199153316
    full relighting        .011570629069016    .014635067460712
    heuristic              .002386284662865    .003352703619959
    fitted constant        .002174512281986    .002992195694645
    learned gate           .002183263876860    .002986120259342

Fitted constant alpha .178200911210555, estimated from training only.
Learned gate reduces held MSE about 10.9% relative to old heuristic,
18.6% relative to candidate, but only .203% relative to fitted constant.
Training MSE is slightly worse than fitted constant. No statistical
advantage over that stronger baseline. Full relighting makes corruption
worse in these conditions, opposite to the clean #95 test.

Actual tests/rc_check.py completed individually on frozen runtime:
16 gradient comparisons across run/interpret, independent stdlib
central-difference max error 3.1796619373927748e-13; fitted constant
independently checked; exact eight-update weights and output text;
15 exact PNG pairs; zero blend exact; 28 eligible/21 supported samples,
152 noneligible unchanged; four malformed checkpoints refused before
PNG output. No target array accepted by nrc_apply. Source selection
strictly earlier observed samples. Eight-update parity, not extended
128-update interpreter parity. 128-update run checkpoint SHA256:
8eec50318688556872b915769cecfda2e181b4b61dae643205e82492b3d7902b.

Mac validation: check exact PR head in separate worktree, run
python3 tests/rc_check.py /absolute/path/to/nex and compare 128-update
probe across run and interpret if practical. Record source/executable
SHA, timing/RSS and failures. Full clean CI/macOS/native, entire parent
stack and #93 source discrepancy remain pending.

Next prioritize diverse held scene families, corruption and lighting
regimes with multiple seeds, general renderer descriptor integration
and calibration that beats the fitted constant before increasing model
capacity. Keep this experiment opt-in. No main/default/Vision changes.
