//go:build nexvision && cgo

package main

import (
	"encoding/binary"
	"math"
	"runtime"
	"strings"
	"testing"
)

func vnum(i int) Val       { return number(float64(i)) }
func varr(x []float64) Val { return Val{K: 1, A: x} }
func vseq(n int) Val {
	a := make([]float64, n)
	for i := range a {
		a[i] = float64((19*i+7)%41-20) / 32
	}
	return varr(a)
}
func vequal(t *testing.T, got, want []float64, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatal("shape mismatch", len(got), len(want))
	}
	for i, z := range got {
		if !(math.Abs(z-want[i]) <= tol) {
			t.Fatal("at", i, "got", z, "want", want[i])
		}
	}
}
func vreject(t *testing.T, f func()) {
	t.Helper()
	defer func() {
		s, ok := recover().(string)
		if !ok || !strings.HasPrefix(s, "vision:") {
			t.Fatalf("expected explicit refusal: %v", s)
		}
	}()
	f()
}
func vpanel(x []float64, split int) Val {
	b := listval()
	for i := 0; i < len(x); i += split {
		vals := x[i:min(i+split, len(x))]
		raw := make([]byte, 4*len(vals))
		for j, v := range vals {
			binary.LittleEndian.PutUint32(raw[4*j:], math.Float32bits(float32(v)))
		}
		*b.L = append(*b.L, stringval(string(raw)))
	}
	return b
}
func TestVisionAffine(t *testing.T) {
	for _, shape := range [][6]int{{3, 5, 3, 7, 1, 1}, {1, 1, 3, 4, 3, 1}, {4, 6, 3, 5, 3, 2}, {3, 5, 2, 4, 3, 1}, {27, 17, 255, 3, 3, 1}} {
		h, w, ci, co, k, st := shape[0], shape[1], shape[2], shape[3], shape[4], shape[5]
		x, wt, b := vseq(h*w*ci), vseq(co*ci*k*k), vseq(co)
		want := make([]float64, 0, h*w*co/(st*st))
		for y := 0; y < h; y += st {
			for z := 0; z < w; z += st {
				for c := 0; c < co; c++ {
					s := b.A[c]
					for j := 0; j < ci; j++ {
						for dy := 0; dy < k; dy++ {
							for dx := 0; dx < k; dx++ {
								yy, xx := y+dy-k/2, z+dx-k/2
								if yy >= 0 && yy < h && xx >= 0 && xx < w {
									s += wt.A[((c*ci+j)*k+dy)*k+dx] * x.A[(yy*w+xx)*ci+j]
								}
							}
						}
					}
					want = append(want, s)
				}
			}
		}
		for _, split := range []int{1, 3, co} {
			a := []Val{x, vpanel(wt.A, split*ci*k*k), stringval("F32"), b, vnum(h), vnum(w), vnum(ci), vnum(co), vnum(k), vnum(st)}
			vequal(t, visionAffine(a).A, want, 0)
		}
	}
}
func TestVisionHalf(t *testing.T) {
	// Exercise the actual panel converter with every finite half encoding.
	raw := make([]byte, 0, 131072)
	want := []float64{}
	for i := 0; i < 65536; i++ {
		v, ok := halfReference(uint16(i))
		if ok {
			raw = binary.LittleEndian.AppendUint16(raw, uint16(i))
			want = append(want, v)
		}
	}
	for first := 0; first < len(want); first += 2048 {
		n := min(2048, len(want)-first)
		p := listval()
		*p.L = append(*p.L, stringval(string(raw[2*first:2*(first+n)])))
		got := visionAffine([]Val{varr([]float64{1}), p, stringval("F16"), varr(make([]float64, n)), vnum(1), vnum(1), vnum(1), vnum(n), vnum(1), vnum(1)})
		vequal(t, got.A, want[first:first+n], 0)
	}
}
func TestVisionAttention(t *testing.T) {
	for _, causal := range []int{0, 1} {
		heads, d, nq, nk := 3, 7, 67, 41
		if causal == 1 {
			nk = nq
		}
		c := heads * d
		q, k, v := vseq(nq*c), vseq(nk*c), vseq(nk*c)
		got := visionAttention([]Val{q, k, v, vnum(heads), vnum(d), vnum(causal)})
		want := make([]float64, len(q.A))
		for i := 0; i < nq; i++ {
			for h := 0; h < heads; h++ {
				limit := nk
				if causal == 1 {
					limit = i + 1
				}
				sum := 0.
				for j := 0; j < limit; j++ {
					dot := 0.
					for l := 0; l < d; l++ {
						dot += q.A[i*c+h*d+l] * k.A[j*c+h*d+l]
					}
					p := math.Exp(dot / math.Sqrt(float64(d)))
					sum += p
					for l := 0; l < d; l++ {
						want[i*c+h*d+l] += p * v.A[j*c+h*d+l]
					}
				}
				for l := 0; l < d; l++ {
					want[i*c+h*d+l] /= sum
				}
			}
		}
		vequal(t, got.A, want, 1e-14)
	}
}
func TestVisionPointwise(t *testing.T) {
	x := vseq(36)
	g, b := vseq(6), vseq(6)
	got := visionNorm([]Val{x, g, b, vnum(3), number(1e-5), vnum(1)})
	ref := tensorGroupSiLU([]Val{x, g, b, vnum(2), vnum(3), vnum(6), vnum(3), number(1e-5)})
	vequal(t, got.A, ref.A, 1e-14)
	vequal(t, visionJoin([]Val{varr([]float64{1, 2}), varr([]float64{3, 4, 5, 6}), vnum(1), vnum(2)}).A, []float64{1, 3, 4, 2, 5, 6}, 0)
	vequal(t, visionUp([]Val{varr([]float64{1, 2, 3, 4}), vnum(2), vnum(2), vnum(1), vnum(1), vnum(1)}).A, []float64{3, 3, 4, 4, 3, 3, 4, 4}, 0)
}
func TestVisionRefusals(t *testing.T) {
	a := []Val{vseq(8), vpanel(vseq(6).A, 4), stringval("F32"), vseq(3), vnum(2), vnum(2), vnum(2), vnum(3), vnum(1), vnum(1)}
	for i, v := range []Val{vseq(9), vpanel(vseq(6).A, 3), stringval("I64"), vseq(4), vnum(3), vnum(0), number(2.5), vnum(0), vnum(2), vnum(2)} {
		bad := append([]Val(nil), a...)
		bad[i] = v
		vreject(t, func() { visionAffine(bad) })
	}
	vreject(t, func() { visionAdd([]Val{varr([]float64{math.Inf(1)}), vseq(1)}) })
	vreject(t, func() { visionUp([]Val{vseq(8), vnum(2), vnum(2), vnum(2), vnum(1), vnum(2)}) })
	vreject(t, func() { visionAttention([]Val{vseq(16), vseq(8), vseq(8), vnum(2), vnum(2), vnum(1)}) })
	vreject(t, func() { visionNorm([]Val{vseq(6), vseq(3), vseq(3), vnum(2), number(0.1), vnum(0)}) })
	for _, bad := range []uint16{0x7c00, 0xfc00, 0x7e01} {
		p := listval()
		*p.L = append(*p.L, stringval(string(binary.LittleEndian.AppendUint16(nil, bad))))
		vreject(t, func() {
			visionAffine([]Val{vseq(1), p, stringval("F16"), vseq(1), vnum(1), vnum(1), vnum(1), vnum(1), vnum(1), vnum(1)})
		})
	}
}

// Regression for intermittent row corruption under Go GC on an M4.
// Exact dyadic data makes the scalar result independent of reduction order.
// Use the actual CLIP projection shape and avoid any checkpoint or file IO.
func TestVisionProjectionDuringGC(t *testing.T) {
	const m, n, k = 77, 768, 768
	x, w := vseq(m*k).A, vseq(n*k).A
	want, got := make([]float64, m*n), make([]float64, m*n)
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			for z := 0; z < k; z++ {
				want[i*n+j] += x[i*k+z] * w[j*k+z]
			}
		}
	}
	done, exited := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(exited)
		for {
			select {
			case <-done:
				return
			default:
				runtime.GC()
			}
		}
	}()
	defer func() { close(done); <-exited }()
	for rep := 0; rep < 1024; rep++ {
		visMM(m, n, k, x, k, w, k, got, n, true)
		for i, z := range got {
			if z != want[i] {
				t.Fatalf("iteration %d row %d column %d got %g want %g", rep, i/n, i%n, z, want[i])
			}
		}
	}
}
