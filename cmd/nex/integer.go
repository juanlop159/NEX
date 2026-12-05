package main

import (
	"math"
	"strconv"
)

// An explicit integer value; never routed through binary64 arithmetic.
func intVal(x int64) Val { return Val{K: 4, I: x} }
func toI64(x Val) Val {
	switch x.K {
	case 4:
		return x
	case 2:
		v, e := strconv.ParseInt(x.S, 10, 64)
		if e != nil {
			fail("invalid i64 decimal")
		}
		return intVal(v)
	case 0:
		// Accept only the safe-integer region, not already-rounded large literals.
		if math.IsNaN(x.N) || math.IsInf(x.N, 0) || math.Trunc(x.N) != x.N || math.Abs(x.N) > 9007199254740991 {
			fail("i64: use a decimal string for large integers")
		}
		return intVal(int64(x.N))
	default:
		fail("i64: expected decimal string or safe integer")
	}
	return Val{}
}
func toF64(x Val) Val {
	if x.K == 0 {
		return x
	}
	if x.K != 4 {
		fail("f64: expected numeric value")
	}
	f := float64(x.I)
	if f >= 9223372036854775808.0 || int64(f) != x.I {
		fail("f64: inexact conversion")
	}
	return number(f)
}
func checkedI64(op int, a, b Val) Val {
	if a.K != 4 || b.K != 4 {
		fail("mixed i64/f64: explicit conversion required")
	}
	x, y := a.I, b.I
	switch op {
	case Add:
		if (y > 0 && x > math.MaxInt64-y) || (y < 0 && x < math.MinInt64-y) {
			fail("i64 overflow")
		}
		return intVal(x + y)
	case Sub:
		if (y > 0 && x < math.MinInt64+y) || (y < 0 && x > math.MaxInt64+y) {
			fail("i64 overflow")
		}
		return intVal(x - y)
	case Mul:
		if x == 0 || y == 0 {
			return intVal(0)
		}
		if (x == math.MinInt64 && y == -1) || (y == math.MinInt64 && x == -1) {
			fail("i64 overflow")
		}
		z := x * y
		if z/y != x {
			fail("i64 overflow")
		}
		return intVal(z)
	case Div:
		if y == 0 {
			fail("i64 division by zero")
		}
		if x == math.MinInt64 && y == -1 {
			fail("i64 overflow")
		}
		return intVal(x / y)
	case Mod:
		if y == 0 {
			fail("i64 division by zero")
		}
		return intVal(x % y)
	case Eq:
		return truth(x == y)
	case Ne:
		return truth(x != y)
	case Lt:
		return truth(x < y)
	case Le:
		return truth(x <= y)
	case Gt:
		return truth(x > y)
	case Ge:
		return truth(x >= y)
	default:
		fail("unsupported i64 operation")
	}
	return Val{}
}
