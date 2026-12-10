# Multiscale detail budgets

The packed 2D Haar transform in lib/multiscale.nex uses separable
average/difference halves, with recursive low-low bands. This is a
known orthogonal wavelet basis with non-unit scaling, not a novel
transform. HWC channels are independent. Both spatial dimensions
must be divisible by 2^levels, levels 1..10. The input is copied and
a single reusable line buffer suffices. Inverse applies the opposite
axis order and reverse levels. Exact dyadic fixtures round-trip
exactly; arbitrary FP64 inputs are not guaranteed bit reversible.

The selector always retains the coarsest approximation and chooses
exactly K individual detail coefficients using a worst-first heap.
A detail at level l has basis squared norm 4^l, so its omission adds
4^l*c^2 to the squared reconstruction error in exact arithmetic.
Choosing the K largest such scores is optimal for SSE under this
fixed basis and equal coefficient cost, with smaller packed index
winning exact ties. This does NOT optimise perceived quality, entropy
coded bit cost, neural computation or arbitrary spatial constraints.
The heap costs O(K) elements (K<=65,536), and selection returns dense
filtered coefficients and mask. It is a reference for later sparse
refinement kernels, not yet a compressed representation. No savings
in model evaluations are claimed.

The independent Fraction oracle constructs each basis function directly
from its signed spatial support instead of repeating the separable
algorithm. It checks packed coefficients, all mask entries,
reconstruction and exact omitted energy for two 4x8x2 fixtures and
five budgets (0,1,7,12,60), including ties, monotonic error, and zero
error at full retention: 1,418 exact outputs and six invalid cases.
Existing models and golden tests are unchanged.
