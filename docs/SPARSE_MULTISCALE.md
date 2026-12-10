# Sparse multiscale region access

The reference Haar representation now has a sparse execution path.
nhr_pack converts a dense coefficient array plus an explicit mask to
sorted index/value arrays. The coarsest LL band is mandatory, detail
coefficients not present are zero. The sparse format is not entropy
coding and is not a serialized file format. nhr_validate rejects
duplicate, unordered, out-of-range, noninteger or missing coarse
indices and unbounded coefficients.

nhr_region reconstructs a rectangular HWC region directly from this
payload. Each pixel follows one coarse-to-fine coefficient path,
fetching three detail values at each level by binary search. Vertical
then horizontal arithmetic follows the inverse transform. It never
allocates the full dense source or inverse. With S retained values,
L levels and R requested scalar outputs, the logical payload is 2S
numeric elements (FP64 indices and values), region output R and O(1)
scalar temporaries per path; lookup cost O(R L log S) plus O(S L)
validation. This is a tradeoff against a dense inverse, not a claim
of speed at full resolution. A 1024x1024 single-channel LL-only
fixture reconstructs a 2x2 region from two stored numeric elements,
not an image generation claim. Logical canvas remains capped at
1,048,576 scalar positions, as in the rest of the reference library.

The independent oracle expands direct signed basis functions and
checks 388 exact dyadic outputs, including out-of-order overlapping
regions, boundary pixels, four detail budgets, and the large logical
canvas. Seven invalid cases must fail on each execution route.
The dense transform/selector and all historical goldens remain intact.
