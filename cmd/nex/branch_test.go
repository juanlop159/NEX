package main

import (
	"fmt"
	"math"
	"reflect"
	"testing"
)

func runProbe(v *VM, input Val) (result Val, failure string) {
	defer func() {
		if r := recover(); r != nil {
			failure = fmt.Sprint(r)
		}
	}()
	result = v.run("probe", []Val{input})
	return
}

func probeProgram(code []Instr) *Program {
	f := &Fn{Name: "probe", Params: 1, Slots: 1, Code: code}
	verifyStack(f)
	return &Program{Magic: "NEXBC1", Functions: map[string]*Fn{"probe": f}}
}

func TestBranchDispatch(t *testing.T) {
	for _, jump := range []int{Jz, Jnz} {
		for _, op := range []int{Eq, Ne, Lt} {
			// Keep an unrelated operand live across the branch.
			code := []Instr{{Op: Num, N: 10}, {Op: Get}, {Op: Num}, {Op: op}, {Op: jump, A: 7},
				{Op: Num, N: 1}, {Op: Jmp, A: 8}, {Op: Num, N: 2}, {Op: Add}, {Op: Ret}}
			copyOfCode := append([]Instr(nil), code...)
			p := probeProgram(code)
			for _, arg := range []Val{number(0), number(math.Copysign(0, -1)), number(1), number(-1),
				number(math.NaN()), number(math.Inf(1)), number(math.Inf(-1)), stringval("0"), intVal(0), listval(), {K: 1}} {
				full := &VM{p: p, trace: newLabTrace()}
				want, problem := runProbe(full, arg)
				fast := &VM{p: p}
				got, err := runProbe(fast, arg)
				if got.K != want.K || got.N != want.N || err != problem || fast.depth != 0 {
					t.Fatalf("jump %d op %d kind %d: %v %q, want %v %q", jump, op, arg.K, got, err, want, problem)
				}
				expected := ""
				if arg.K == 4 {
					expected = "mixed i64/f64: explicit conversion required"
				} else if op == Lt && arg.K != 0 {
					expected = "expected number"
				}
				if problem != expected {
					t.Fatalf("op %d kind %d: failure %q, want %q", op, arg.K, problem, expected)
				}
				if problem != "" {
					continue
				}
				if op == Eq && arg.K == 0 {
					n := 12.0
					if (arg.N == 0) == (jump == Jz) {
						n = 11
					}
					if got.N != n {
						t.Fatalf("signed zero or unordered operand: %v got %v want %v", arg.N, got.N, n)
					}
				}
				trace := full.trace
				if (trace.total != 8 && trace.total != 9) || trace.opcodes[Get] != 1 || trace.opcodes[op] != 1 || trace.opcodes[jump] != 1 {
					t.Fatal("unfaithful trace", trace)
				}
				for _, left := range []int64{0, 1} {
					meter := &VM{p: p, limited: true, budget: trace.total - left}
					value, failure := runProbe(meter, arg)
					if meter.budget != 0 || (left == 0 && (failure != "" || value.N != want.N)) ||
						(left == 1 && failure != "interactive instruction budget exhausted") {
						t.Fatalf("budget short by %d: %v %q (%d remaining)", left, value, failure, meter.budget)
					}
				}
			}
			if !reflect.DeepEqual(code, copyOfCode) {
				t.Fatal("modified shared bytecode")
			}
		}
	}
}

func TestBranchChangedLocal(t *testing.T) {
	f := &Fn{Name: "probe", Params: 1, Slots: 2, Code: []Instr{
		{Op: Get}, {Op: Set, A: 1}, {Op: Get, A: 1}, {Op: Num, N: -3.25}, {Op: Eq}, {Op: Jnz, A: 8},
		{Op: Num, N: 1}, {Op: Ret}, {Op: Num, N: 2}, {Op: Ret},
	}}
	verifyStack(f)
	v := VM{p: &Program{Magic: "NEXBC1", Functions: map[string]*Fn{"probe": f}}}
	for _, test := range []struct{ x, want float64 }{{-3.25, 2}, {0, 1}, {math.Nextafter(-3.25, 0), 1}, {-3.25, 2}} {
		got, err := runProbe(&v, number(test.x))
		if err != "" || got.N != test.want {
			t.Fatalf("%g: %v, %q", test.x, got.N, err)
		}
	}
}

func TestBranchInteriorTarget(t *testing.T) {
	// Both paths enter the same Num, one without using the adjacent Get.
	p := probeProgram([]Instr{{Op: Get}, {Op: Jz, A: 4}, {Op: Num, N: 9}, {Op: Jmp, A: 5},
		{Op: Get}, {Op: Num, N: 9}, {Op: Eq}, {Op: Jz, A: 10},
		{Op: Num, N: 1}, {Op: Ret}, {Op: Num, N: 2}, {Op: Ret}})
	for i, want := range []float64{2, 1} {
		got, err := runProbe(&VM{p: p}, number(float64(i)))
		if err != "" || got.N != want {
			t.Fatalf("%d: %v, %q", i, got.N, err)
		}
	}
}

func BenchmarkBranchChain(b *testing.B) {
	// The reference interpreter tests a sequence of small constants.
	var code []Instr
	for n := 0; n < 26; n++ {
		code = append(code, Instr{Op: Get}, Instr{Op: Num, N: float64(n)}, Instr{Op: Eq}, Instr{Op: Jz, A: len(code) + 6}, Instr{Op: Num, N: float64(n)}, Instr{Op: Ret})
	}
	code = append(code, Instr{Op: Num, N: -1}, Instr{Op: Ret})
	v := VM{p: probeProgram(code)}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		n := float64(i % 26)
		if v.run("probe", []Val{number(n)}).N != n {
			b.Fatal(n)
		}
	}
}
