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
