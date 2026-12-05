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
