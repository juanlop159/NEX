# Packed online attention

no_mha consumes packed Q/K [tokens,heads,d] and V [tokens,heads,dv].
Each query/head has its own half-open key interval. Empty intervals
produce exact zeros. no_causal constructs inclusive causal masks with
an optional preceding-token window and query offset, with the diagonal
counted in the window. This is a scalar NEX reference, not a GPU kernel.

Per block the algorithm computes scores, updates the global maximum and
rescales both accumulated numerator and denominator before adding new
exponentials. The output row itself holds the numerator; the sole extra
numeric array is block_size score values, capped at 4096. There are no
head-specific copies or full score matrices. Q/K/V, masks and output
remain resident. Logical scratch is 8*block_size bytes, excluding VM
objects and allocator overhead. Work and shape caps remain unchanged.

Blockwise softmax changes floating-point association relative to the
three-pass dense reference. Numerical equivalence is required against
independent Python math with the existing online-attention thresholds
(rel 1e-8, abs 1e-9), not claimed bitwise. The exact SIMD dense path
remains the default transformer attention; this function is opt-in.
No arbitrary discontiguous masks, grouped-query attention, KV cache,
GPU kernel or speed benchmark is claimed.

The fixture compares 72 activations from six block widths including a
short final block, distinct per-head intervals, an empty interval and
causal windows. A second extreme-logit case explicitly raises the peak
between blocks. Seven refusals exercise invalid sizes, mask bounds,
fractional positions, invalid query offsets and unbounded inputs.
