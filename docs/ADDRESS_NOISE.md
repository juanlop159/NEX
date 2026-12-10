# Coordinate-addressed noise

The reference generator now supports random access without changing its
historical seed sequence. nra_jump computes Park-Miller state after n
transitions by exponentiation by squaring. Modular multiplication uses
repeated doubling/addition with intermediate values below 2^32, so no
integer-valued binary64 product exceeds its exact range. nra_span
evaluates only the Box-Muller pairs intersecting a requested interval;
an odd start selects the sine sample of the first pair. The existing
im_noise remains unchanged. nra_region maps a rectangular HWC tile
within logical THWC coordinates to row spans, checking all products
before address construction. It allocates only the region and one row.

The logical stream is restricted to 2,147,483,646 samples (one PRNG
period); this is not an independent random stream per tile, not a
cryptographic RNG and not a claim of superior statistical quality.
Generation order no longer determines which noise values a region
receives. This is useful for deterministic recomputation, tile retries,
distributed scheduling and partial refinement. Within a given runtime
the low-index outputs must be bit-identical to im_noise. Across math
implementations the Gaussian values use the existing FP64 numerical
contract; integer states must be exact. The independent Python oracle
uses arbitrary-precision modular exponentiation, 36 state values
including period boundaries, 444 Gaussian outputs, and six refusals.

No model-quality, GPU or end-to-end speed claim is made.
