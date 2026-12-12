# Persistent convolution chain

The reference chain composes two immutable local convolution sessions
with either pointwise ReLU or spatial GroupNorm followed by ReLU.
A source no-op skips both convolutions and the bridge. Otherwise the
first session updates conservative local output tiles. The bridge is
fully materialised and recomputed, even for the pointwise variant.
The second session compares every intermediate pixel numerically to
its own previous snapshot, so changed global statistics cannot be
incorrectly treated as local. Both convolution sessions own snapshots
of their parameters and input. Configuration and normalisation weights
are copied at opening. Returned nested state remains immutable by
caller contract. The final state is only returned after both stages
succeed; no previous state is modified.

This is a small executable architecture experiment, not a complete
U-Net cache. The full intermediate materialisation and comparison
are intentional costs. The next optimization may avoid full bridge
materialisation only for a provably local bridge, with parity against
this reference. Global attention, time conditioning, changed weights
and arbitrary graph dependencies are not covered. The telemetry
reports selected positions, not actual dense-policy kernel work.

The independent oracle uses dense convolution, independent group
statistics, per-pixel change comparisons and receptive field
enumeration. It checks 1,624 values/metadata over eight transitions,
with exact local/dense parity and the established FP64 tolerance for
independent global normalization. The first corner edit must keep
the second local layer partially clean with ReLU, but require full
selection with GroupNorm on this fixture. Six invalid requests
must be rejected. No speedup is claimed.
