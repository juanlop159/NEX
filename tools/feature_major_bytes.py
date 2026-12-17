"""Exact little-endian byte-lane checks for feature-major host sidecars.

Only layout and finite exponent bits are inspected; no float conversion.
The caller retains the original bounded slab and source/sidecar identity checks.
"""
WIDTH={"F32":4,"F16":2,"BF16":2}
HIGH_7=bytes(128 if value&127==127 else 0 for value in range(256))
HIGH_5=bytes(128 if value&124==124 else 0 for value in range(256))

def finite_lanes(raw,dtype):
    w=WIDTH[dtype]
    if len(raw)%w:raise ValueError("partial selected weight")
    if dtype=="F16":
        return b"\x80" not in raw[1::2].translate(HIGH_5)
    # BF16 and F32 split the exponent across the top two bytes.
    # Align byte lanes, then test both required exponent portions using
    # exact integer AND. int.from_bytes does not convert any weight to float.
    high=raw[w-1::w].translate(HIGH_7)
    low=raw[w-2::w]
    return not (int.from_bytes(high,"little") & int.from_bytes(low,"little"))

def row_matches(data,want,width,outputs,index):
    # Compare each source byte lane to the corresponding packed lane.
    # No per-element slices, reconstructed words, or rounded values.
    return all(data[index*width+b::outputs*width]==want[b::width]
               for b in range(width))
