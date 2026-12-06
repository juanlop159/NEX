# Static types

NEX checks types when it compiles. Annotations are optional: code without them keeps working and compiles to the same bytecode as before. Where types are known, mistakes that used to stop a program while it ran are reported with file and line before it starts.

```nex
struct Vec { x: num, y: num }
struct Pair[A, B] { first: A, second: B }

pure fn dot(a: Vec, b: Vec) -> num { return a.x*b.x + a.y*b.y; }
pure fn swap[A, B](p: Pair[A, B]) -> Pair[B, A] { return Pair(p.second, p.first); }

fn main() {
 let v = Vec(3, 4);
 let w = Vec(y: 2, x: 1);
 print(dot(v, w));              # 11
 let p = swap(Pair(1, "one"));
 print(p.first);                # one
 print(v.z);                    # refused: Vec has no field z
}
```

The checker is part of the compiler written in NEX (`core/compiler.nex`). It runs identically on the Go host and on `nexvm`, the native NEX virtual machine. No bytecode instruction or builtin was added.

## Types

| Type | Values |
|---|---|
| `num` | binary64 number; also the result of comparisons (0 or 1) |
| `i64` | exact signed 64-bit integer (see [NUMERICS.md](NUMERICS.md)) |
| `str` | byte string |
| `array` | fixed-length array of `num` |
| `list[T]` | growable list whose elements are `T` |
| `Name`, `Name[T, U]` | a struct or an enum, with its type arguments if it has parameters |
| `m`, `m/s`, `kg*m^2/s^2` | a `num` measured in that unit (see [Units](#units)) |
| `any` | a value whose type is checked only when the program runs |

Two types are *consistent* when they are equal, or equal everywhere neither says `any`. `list[any]` is consistent with `list[num]`; `Pair[num, str]` is not consistent with `Pair[num, num]`. A value may be used wherever a consistent type is expected. Structs are nominal: two structs with the same fields are different types. Nothing converts implicitly; `i64(x)` and `f64(x)` convert between the number types.

## Declarations

```nex
struct Name[T, U] { field: Type, other: Type }      # type parameters are optional
fn name[T](a: Type, b) -> Type { ... }              # every annotation is optional
pure fn name(a: Type) -> Type { ... }
let x = expression;                                 # the type of the expression
let x: Type = expression;
```

- A parameter or a return type without an annotation is `any`.
- A variable has the type of its initializer, or its annotation. That type is fixed: a later assignment must be consistent with it. Write `let x: any = ...` for a variable that holds values of different types.
- `(e: Type)` states the type of an expression in place. It follows the same rule as an annotation: the stated type must be consistent with what is known. It is how typed code reads a value that arrives as `any`: `(thing: Vec).x`.
- Structs and functions may be used before they are declared, in any file of the program.
- A struct and a function cannot share a name; a struct cannot be named like a builtin type or function.

## Structs

`Name(a, b)` builds a value with the fields in declaration order; `Name(x: a, y: b)` names them, in any order. All fields must be given. `value.field` reads a field and `value.field = e;` writes it; the value's struct type must be known, so a field of an `any` value needs an annotation first (`let v: Vec = thing;`).

Assignment works through any chain of indexes and fields: `board.rows[0][1].value = 5;`.

A struct value is a list of its fields in declaration order. Field access compiles to an index with a constant, so it costs what `v[0]` cost before. Untyped code that receives a struct sees that list. Structs are compared by identity, like lists.

## Enums and `match`

An enum is a value that is exactly one of several named variants, each with its own fields. `match` takes it apart and the compiler checks that every variant is handled.

```nex
enum Shape { Circle(r: num), Rect(w: num, h: num), Empty }

pure fn area(s: Shape) -> num {
 match s {
  Circle(r)  { return 3 * r * r; }
  Rect(w, h) { return w * h; }
  Empty      { return 0; }
 }
}
```

Leaving out `Empty` is refused: `match is not exhaustive: missing Empty`.

- **Variants** are written like structs, `Circle(2)` or `Rect(w: 3, h: 4)`; one without fields is a bare name, `Empty`. Variant names are global and cannot repeat a type, function or other variant name. A local variable of the same name wins.
- **Generic enums** take type parameters: `enum Option[T] { Some(value: T), None }`. `None` has type `Option[any]` and is accepted wherever any `Option[T]` is expected. Recursive enums are allowed.
- **`match value { Variant(a, b) { ... } ... }`** binds the fields by position; `_` ignores one. A variant with fields must list them (`Circle(_)` if none is wanted). A final arm named `_` takes every variant not listed; it is refused if nothing is left for it, and no arm may follow it. Every arm is a block.
- The value must have a known enum type; a value of type `any` needs `(value: Shape)` first.
- A `match` returns on every path exactly when all of its arms do, so a function can end in one.
- Arms bind copies of the references, as everywhere else in NEX: inside a `pure fn` a bound value is not a local built there and cannot be changed.
- **Run time:** an enum value is a list `[tag, field, ...]` with the tag the variant's position; `match` compares the tag and indexes the fields. No opcode was added. A value that reaches a `match` without being a variant of its enum (only possible through `any`) is not reliably detected: the tag is read from position 0, so a struct or array whose first element is a valid tag is taken for that variant, and other values stop the program with whatever error indexing them gives. `no variant matched` is reached only when the tag is outside the enum.

`lib/option.nex` provides `Option[T]` and `Result[T, E]` with `is_some`, `unwrap_or`, `expect`, `is_ok`, `ok_or` and `result_or`; `tests/option.nex` checks them.

## Generics

Struct and function declarations take type parameters in brackets. Type arguments are never written at a call: they are inferred from the arguments, and a parameter that no argument determines is `any`.

```nex
pure fn first[T](xs: list[T]) -> T { return xs[0]; }
let n: num = first(numbers);        # T = num
let s: num = first(strings);        # refused: cannot initialize s: num with a value of type str
```

Inside a generic declaration a type parameter is opaque: its values can be stored, passed, returned and compared with `==`, nothing else. Generics are erased; one compiled function serves every type.

## Rules

| Construct | Requires | Result |
|---|---|---|
| `a + b`, `-`, `*`, `/`, `%` | both `num` or both `i64` | that type |
| `a < b`, `<=`, `>`, `>=` | both `num` or both `i64` | `num` |
| `a == b`, `a != b` | consistent types; not two arrays | `num` |
| `-a` | `num` or `i64` | that type |
| `!a`, `a && b`, `a \|\| b`, `if`, `while` | `num` | `num` |
| `c[i]` | `i` is `num`; `c` is `str`, `array` or `list[T]` | `num`, `num`, `T` |
| `v.f` | `v` is a struct with field `f` | the field type |
| `c[i] = e;` | `c` is `array` or `list[T]`, never `str`; `e` consistent with the element | |
| `f(args)` | each argument consistent with its parameter | the return type |

Wherever a rule names a type, `any` is also accepted and the check is left to the running program. Mixing `num` and `i64`, comparing values of unrelated types, indexing with a non-number, using a non-number as a condition and passing a string where a number is expected are refused at compile time; several of these used to trap at run time (`i64(1) + 1`, `s[i64(1)]`, `text("x")`).

Builtins have fixed signatures:

| Builtins | Signature |
|---|---|
| `sqrt sin cos exp log abs floor assert arg` | `(num) -> num` |
| `min max` | `(num, num) -> num` |
| `array` | `(num) -> array` |
| `list` | `() -> list[any]` |
| `len` | `(str, array or list) -> num` |
| `push` | `(list[T], T) -> num` |
| `pop` | `(list[T]) -> T` |
| `put` | `(list[T], num, T) -> num` or `(array, num, num) -> num` |
| `slice` | `(str, num, num) -> str` |
| `concat resolve` | `(str, str) -> str` |
| `unquote read absolute` | `(str) -> str` |
| `parse_number is_absolute arity` | `(str) -> num` |
| `text` | `(num or i64) -> str` |
| `i64` | `(num, i64 or str) -> i64` |
| `f64` | `(i64 or num) -> num` |
| `write_text` | `(str, str) -> num` |
| `ppm png` | `(str, num, num, array) -> num` |
| `wav` | `(str, num, array) -> num` |
| `error` | `(str) -> any` |
| `primitive` | `(str, list[any]) -> any` |
| `print is_number is_i64` | `(any) -> num` |
| `seconds` | `() -> num` |

## Units

A unit is declared once and then used as a type. A value of type `m/s` is a `num` that the compiler knows is a length divided by a time. Units are checked through arithmetic and erased: the running program computes with plain numbers and pays nothing.

```nex
unit m; unit s; unit kg;
unit N = kg*m/s^2;                 # a derived unit is a name for a product of powers

pure fn kinetic(mass: kg, v: m/s) -> kg*m^2/s^2 { return 0.5 * mass * v * v; }
pure fn spring_period(mass: kg, k: N/m) -> s { return 2 * 3.141592653589793 * sqrt(mass / k); }

fn main() {
 let g: m/s^2 = 9.81;
 let t: s = 2;
 let v = g * t;                    # m/s
 print(kinetic(3, v));
 print(v + t);                     # refused: operator + needs the same unit on both sides, found m/s and s
}
```

`spring_period` compiles only because `sqrt(kg / (kg/s^2))` is `s`: the dimensions of the formula are proved before it runs.

| Construct | Rule |
|---|---|
| unit expression | names joined by `*` and `/`, whole powers with `^`, `1` for an empty numerator: `m/s^2`, `1/s`, `s^-1` |
| `a * b`, `a / b` | units multiply and divide; a plain `num` is a factor without unit |
| `a + b`, `a - b`, `a % b`, comparisons, `==`, `min`, `max` | the same unit on both sides |
| `-a`, `abs(a)`, `floor(a)` | the unit of `a` |
| `sqrt(a)` | half of every power; refused if a power is odd |
| `sin cos exp log`, an index, a condition | a plain `num`: `exp(-b*t/mass)` is accepted only when the exponent has no unit |
| `text(a)`, `print(a)` | any quantity; the number is printed without its unit |
| a number literal | takes the unit expected where it is written: `let g: m/s^2 = 9.81;`, `d > 10`, `move(p, 5)`; as a factor it stays a plain number |
| `(e: m)`, `(q: num)` | the only way a computed plain number gains a unit or a quantity loses it |
| `fn lerp[unit U](a: U, b: U, t: num) -> U` | a unit parameter: any quantity, inferred at the call; arithmetic on it is allowed |

A quantity never becomes a plain number, or the reverse, by assignment or by passing it: `let n: num = distance;` is refused. Unit parameters also work on structs (`struct Vec2[unit U] { x: U, y: U }`) and inside products (`fn rate[unit U](total: U, t: s) -> U/s`). Arrays hold plain numbers; a `list[m]` holds quantities.

`lib/units.nex` declares the SI base units and the common derived ones. `lib/laws.nex` states physical laws with their units, and `tests/laws.nex` validates seven of them against analytic references, each within a stated error budget (integrators against closed-form solutions, with budgets taken from the integrator's known error terms).

Not included: scale conversion between units of the same dimension (`km` to `m`), units on array elements, and error bounds propagated through a computation.

## Returns

A function that declares a return type must return a value of that type on every path. A path ends at `return`, at an `if` whose two branches both end, or at a call to `error(...)` used as a statement. A loop is never taken to end a path, so a `while` that always returns must still be followed by a `return` or an `error`. Functions without a declared return type keep the old rule and return 0 when control reaches the end.

## Pure functions

`pure fn` is a contract the compiler checks:

1. It does no input or output: it cannot call `print`, `read`, `write_text`, `ppm`, `png`, `wav`, `arg`, `seconds`, `resolve`, `absolute`, `is_absolute`, `arity` or `primitive`.
2. It calls only functions declared `pure`.
3. It changes only values it built itself. `push`, `pop`, `put` and assignment to an element or field are allowed on a local variable initialized with `list()`, `array(n)` or a struct construction, and only one level deep (`mine[i] = e;`, `mine.f = e;`). Such a variable can only be reassigned another newly built value.

So a pure function cannot change anything its caller can see, and its result depends only on its arguments. It may still stop the program (`error`, `assert`, a failed index) or not terminate. Rule 3 is deliberately conservative: an alias of a local (`let b = mine;`) or a nested target (`mine.items[0] = e;`) is refused even when it would be harmless.

## What is checked when

Types are erased after checking. There are no run-time type tags for structs or generics, and a value that arrives as `any` is trusted when it is given a type:

```nex
fn untyped() { return "text"; }
let n: num = untyped();     # accepted; n + 1 then stops the program at run time
```

Annotated code is therefore checked against other annotated code and against literals and builtins; the boundary with unannotated code is not checked. Typing more of a program moves more of its errors to compile time.

## Diagnostics

Every compile error names the file and line, then the problem: `shapes.nex:12: argument 1 of area: expected Rect, found Vec`. The exact texts are fixed by the conformance suite.

## Conformance

`python3 tests/types_conformance.py` runs every case on the Go host and on `nexvm`:

- `tests/types/accept/`: 17 programs that must compile and print exactly the output written in the file, covering structs, inference, generic structs and functions, `i64`, pure functions, return paths, assignment paths, declarations across files, the boundary with untyped code, stated types, units, enums and `match`.
- `tests/types/reject/`: 135 programs that must be refused with exactly the diagnostic written in the file, one rule each.
- `tests/types/erasure/`: an annotated program and the same program without annotations must compile to byte-identical bytecode.

Before this change was accepted, every `.nex` file of the repository was compiled by the previous compiler and by this one: the 47 programs both accept produce byte-identical bytecode. One example the previous compiler accepted is now refused (`examples/native_string.nex` indexes with an `i64`); it already stopped with `expected number` when run on the VM.

## Not in this version

- No `null`: a value that may be absent is an `Option[T]`. No `if let` or `match` as an expression; no guards or nested patterns in `match` arms.
- No methods, traits or interfaces; no first-class functions.
- No explicit type arguments at calls and no bounds on type parameters.
- No run-time checks where `any` meets a type (see above).
- Types do not yet change the generated code. The typed intermediate representation and native lowering are separate gates of the [roadmap](../ROADMAP.md).
- The compiler's own source is kept in the unannotated subset so the previous release can still build it.
