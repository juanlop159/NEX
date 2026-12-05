package main

import (
	"math"
	"math/big"
	"math/rand"
	"testing"
)

func TestIntegerDifferential(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	xs := []int64{0, 1, -1, math.MaxInt64, math.MinInt64, 2, -2, 9007199254740993}
	for i := 0; i < 200; i++ {
		xs = append(xs, int64(r.Uint64()))
	}
	for _, a := range xs {
		for _, b := range xs[:24] {
			for _, op := range []int{Add, Sub, Mul, Div, Mod} {
				x, y := big.NewInt(a), big.NewInt(b)
				z := new(big.Int)
				invalid := false
				switch op {
				case Add:
					z.Add(x, y)
				case Sub:
					z.Sub(x, y)
				case Mul:
					z.Mul(x, y)
				case Div:
					if b == 0 {
						invalid = true
					} else {
						z.Quo(x, y)
					}
				case Mod:
					if b == 0 {
						invalid = true
					} else {
						z.Rem(x, y)
					}
				}
				invalid = invalid || !z.IsInt64()
				var got Val
				var pan any
				func() { defer func() { pan = recover() }(); got = checkedI64(op, intVal(a), intVal(b)) }()
				if (pan != nil) != invalid || (!invalid && got.I != z.Int64()) {
					t.Fatalf("op %d a %d b %d got %v panic %v expected %v", op, a, b, got.I, pan, z)
				}
			}
		}
	}
}
