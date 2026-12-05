# Native function signatures

The object and direct-image compilers accept optional parameter and return
annotations. Unannotated positions retain the original i64 contract.

```nex
fn append_first(s: string, out: list): bool {
    if i64(len(s)) == i64(0) { return 0; }
    push(out, i64(s[i64(0)]));
    return 1;
}
```

Up to eight arguments occupy x0–x7, one word each. Results in x0 are i64
or bool. Entry is always main() returning i64. Conditions use bool, and
comparison results and the legacy native literals 0 and 1 have that type.
The native declaration reader shares the NEX lexer, statement parser and
expression parser with the hosted compiler. Annotations currently apply to
native input only.

Strings and lists are borrowed for the dynamic extent of a call. The frame
that created a value owns its storage. A callee may read string bytes,
mutate list elements, retain local aliases and pass them to nested calls.
List mutation is shared, including through two arguments referring to the
same list. Lists contain only integers. References cannot be manufactured
from integers, returned, stored in a collection or assigned to a global.
Recursion with reference parameters keeps the caller frame alive. Scalar
self-tail calls still reuse the frame. Deep ordinary recursion can exhaust
the OS thread stack.

## Mutable byte buffers

`let b = byte_buffer(size);` allocates a zeroed, fixed-length buffer.
The constructor accepts i64. `b[index]` returns i64, and `b[index]=value;`
checks both the index and the inclusive byte range 0–255. Parameters
annotated `bytes` borrow the buffer under the same lifetime rules as lists.
`i64(len(b))` reads the logical length. A user function already named
`byte_buffer` retains its ordinary call semantics.

Allocation uses a per-invocation 512-byte region plus an eight-byte cursor,
reserved only in functions containing a reachable allocation. Each request
consumes eight header bytes plus its length rounded up to eight bytes. Empty
buffers consume a header. The largest single allocation is 504 bytes.
Loops can allocate repeatedly until the region is full. Exhaustion, invalid
size, bad index and invalid byte values trap before the write. Return reclaims
the entire region. Scalar self-tail recursion resets it; ordinary loop
backedges retain it. Both OS targets use this same stack ABI. Dynamic storage
beyond one region, OS page allocation, individual free, file I/O and recovery
from resource exhaustion remain open.

## Opt-in larger frame region (candidate)

`byte_buffer_large(size)` opts the containing function into a 2048-byte
region. Its individual limit is 2040 bytes. Ordinary `byte_buffer` keeps
its 504-byte individual limit; in a mixed function both allocators share
the larger region, including all headers and padding. The original
512-byte region remains unchanged for functions without a reachable large
allocation. A compact A64 zeroing loop initializes the entire larger
region on entry and scalar tail-frame reuse. The overall 4080-byte native
frame limit and no-escape borrowing rules still apply. This is not an
unbounded heap or an individual free operation.

The separate `examples/native_unit_cli.nex` uses these regions for up to
1024 source bytes, 1024 IR bytes and 1792 code bytes (1980-byte ELF).
The small CLI and expression API retain their original limits. Errors
remain bounded; too-large programs must be rejected rather than truncated.

## List allocation interval analysis

The hosted native backend uses prefix counts of reachable list-allocation
sites to reject backward edges that actually span such a site. A loop
between two allocations is accepted. This preserves the conservative
no-reallocation rule; it does not introduce dynamically allocated lists
or prove that every accepted loop is safe for other resource types.
