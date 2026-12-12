//go:build nexvision && cgo

package main

/*
#cgo LDFLAGS: -framework Accelerate
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <signal.h>
#include <pthread.h>

// Both matrix products have a unit inner stride. The padded row strides
// permit an interleaved attention head and a panel of output channels.
static int vision_mm(int m, int n, int k, double *x, int dx, double *w, int dw,
                      double *out, int dy, int transpose) {
    // On M4, a Go preemption signal delivered during dgemm can corrupt
    // complete rows. Defer only SIGURG, only on this calling thread and
    // only for this BLAS operation. Preserve the previous mask exactly.
    sigset_t blocked, before;
    if (sigemptyset(&blocked) || sigaddset(&blocked, SIGURG) ||
        pthread_sigmask(SIG_BLOCK, &blocked, &before)) return 0;
    cblas_dgemm(CblasRowMajor, CblasNoTrans, transpose ? CblasTrans : CblasNoTrans,
                m,n,k,1.0,x,dx,w,dw,0.0,out,dy);
    return pthread_sigmask(SIG_SETMASK, &before, NULL) == 0;
}

// Source is little-endian, possibly unaligned. Apple Silicon only.
// Exponent checks happen before conversion, also for signaling NaNs.
static int vision_pack(const char *bytes, int width, int count, double *dst) {
    for (int i=0; i<count; ++i) {
        if (width==2) {
            uint16_t bits; memcpy(&bits,bytes+2*i,2);
            if ((bits & 0x7c00)==0x7c00) return 0;
            _Float16 x; memcpy(&x,&bits,2);
            dst[i]=(double)x;
        } else {
            uint32_t bits; memcpy(&bits,bytes+4*i,4);
            if ((bits & 0x7f800000)==0x7f800000) return 0;
            float x; memcpy(&x,&bits,4);
            dst[i]=(double)x;
        }
    }
    return 1;
}
*/
import "C"

import (
	"math"
	"unsafe"
)

// Distinct names matter: BLAS is allowed to change the reduction order.
// This binary never overrides tensor_gemm or the ordered scalar kernels.
func init() {
	register := func(name string, n int, f func([]Val) Val) {
		if _, exists := arities[name]; exists {
			panic("duplicate kernel " + name)
		}
		arities[name] = n
		extraKernels[name] = f
	}
	register("vision_affine", 10, visionAffine)
	register("vision_norm", 6, visionNorm)
	register("vision_attention", 6, visionAttention)
	register("vision_add", 2, visionAdd)
	register("vision_activate", 3, visionActivate)
	register("vision_join", 4, visionJoin)
	register("vision_up", 6, visionUp)
}

const visionMax = 12 * 1024 * 1024
const visionPanel = 1048576
const visionWork = 16_000_000_000

func visNeed(cond bool) {
	if !cond {
		fail("vision: invalid shape, data or work budget")
	}
}
func visInt(v Val, lo, hi int) int {
	visNeed(v.K == 0 && v.N >= float64(lo) && v.N <= float64(hi) && v.N == math.Trunc(v.N))
	return int(v.N)
}
func visArray(v Val) []float64 {
	visNeed(v.K == 1 && len(v.A) > 0 && len(v.A) <= visionMax)
	for _, x := range v.A {
		visNeed(math.Abs(x) <= 1e100)
	}
	return v.A
}
func visResult(x []float64) Val {
	v := Val{K: 1, A: x}
	visArray(v)
	return v
}
func visMM(m, n, k int, x []float64, dx int, w []float64, dw int, y []float64, dy int, tr bool) {
	// Check every leading dimension and the last occupied scalar before cgo.
	rows, cols, flag := k, n, 0
	if tr {
		rows, cols, flag = n, k, 1
	}
	visNeed(m > 0 && n > 0 && k > 0 && dx >= k && dw >= cols && dy >= n &&
		len(x) >= (m-1)*dx+k && len(w) >= (rows-1)*dw+cols && len(y) >= (m-1)*dy+n)
	visNeed(C.vision_mm(C.int(m), C.int(n), C.int(k), (*C.double)(&x[0]), C.int(dx), (*C.double)(&w[0]), C.int(dw), (*C.double)(&y[0]), C.int(dy), C.int(flag)) == 1)
}

// HWC cross correlation with SAME padding and stride 1 or 2; k=1 is a
// pointwise projection. Input panels are whole output rows of OI[HW].
// The NEX program owns checkpoint lookup and range reads.
func visionAffine(a []Val) Val {
	x := visArray(a[0])
	banks := *a[1].list()
	width := 2
	if a[2].str() == "F32" {
		width = 4
	} else {
		visNeed(a[2].str() == "F16")
	}
	bias := visArray(a[3])
	h, w := visInt(a[4], 1, 4096), visInt(a[5], 1, 4096)
	ci, co := visInt(a[6], 1, 8192), visInt(a[7], 1, 12288)
	kernel, stride := visInt(a[8], 1, 3), visInt(a[9], 1, 2)
	visNeed((kernel == 1 || kernel == 3) && h%stride == 0 && w%stride == 0 && (kernel == 3 || stride == 1))
	rows, k := (h/stride)*(w/stride), ci*kernel*kernel
	visNeed(len(x) == h*w*ci && len(bias) == co && rows*co <= visionMax && rows*co*k <= visionWork && k*co <= 32*1024*1024)
	visNeed(len(banks) > 0 && len(banks) <= 128)
	total, largest := 0, 0
	for _, v := range banks {
		size := len(v.str())
		visNeed(size > 0 && size%(width*k) == 0 && size/width <= visionPanel)
		largest = max(largest, size/width)
		total += size / width
	}
	visNeed(total == co*k)
	y := make([]float64, rows*co)
	weights := make([]float64, largest)
	per := min(rows, visionPanel/k)
	var patches []float64
	if kernel == 3 {
		patches = make([]float64, per*k)
	}
	outFirst := 0
	for _, bank := range banks {
		raw := bank.S
		count := len(raw) / (width * k)
		visNeed(C.vision_pack((*C.char)(unsafe.Pointer(unsafe.StringData(raw))), C.int(width), C.int(count*k), (*C.double)(&weights[0])) == 1)
		if kernel == 1 {
			visMM(rows, count, k, x, ci, weights, k, y[outFirst:], co, true)
		} else {
			// Rearrange OIHW to OHWI once per panel. Input patches can
			// then be built with contiguous copies instead of gathers.
			packed := make([]float64, count*k)
			for o := 0; o < count; o++ {
				for j := 0; j < ci; j++ {
					for t := 0; t < 9; t++ {
						packed[o*k+t*ci+j] = weights[o*k+j*9+t]
					}
				}
			}
			for first := 0; first < rows; first += per {
				take := min(per, rows-first)
				for i := 0; i < take; i++ {
					r := first + i
					py, px := stride*(r/(w/stride)), stride*(r%(w/stride))
					patch := patches[i*k : (i+1)*k]
					for dy := -1; dy <= 1; dy++ {
						iy := py + dy
						dest := patch[(dy+1)*3*ci : (dy+2)*3*ci]
						if iy < 0 || iy >= h {
							clear(dest)
							continue
						}
						left, right := max(0, px-1), min(w, px+2)
						off := (left - px + 1) * ci
						clear(dest[:off])
						end := off + copy(dest[off:], x[(iy*w+left)*ci:(iy*w+right)*ci])
						clear(dest[end:])
					}
				}
				visMM(take, count, k, patches, k, packed, k, y[first*co+outFirst:], co, true)
			}
		}
		outFirst += count
	}
	for r := 0; r < rows; r++ {
		for j, b := range bias {
			y[r*co+j] += b
		}
	}
	return visResult(y)
}

// LayerNorm (groups=0) or GroupNorm over [spatial,channels]. Group
// statistics cover the entire image, independent of the GEMM tiles.
func visionNorm(a []Val) Val {
	x, gain, bias := visArray(a[0]), visArray(a[1]), visArray(a[2])
	groups := visInt(a[3], 0, 128)
	eps := a[4].num()
	silu := visInt(a[5], 0, 1)
	c := len(gain)
	visNeed(eps > 0 && eps <= 1 && len(bias) == c && len(x)%c == 0 && c <= 8192)
	rows := len(x) / c
	y := make([]float64, len(x))
	repeat, width, step, outer := rows, c, c, c
	if groups == 0 {
		groups = rows
		repeat = 1
	} else {
		visNeed(c%groups == 0)
		width = c / groups
		outer = width
	}
	for g := 0; g < groups; g++ {
		base := g * outer
		mean, variance := 0.0, 0.0
		for i := 0; i < repeat; i++ {
			offset := base + i*step
			for _, v := range x[offset : offset+width] {
				mean += v
			}
		}
		mean /= float64(repeat * width)
		for i := 0; i < repeat; i++ {
			offset := base + i*step
			for _, v := range x[offset : offset+width] {
				z := v - mean
				variance += float64(z * z)
			}
		}
		den := math.Sqrt(variance/float64(repeat*width) + eps)
		for i := 0; i < repeat; i++ {
			off := base + i*step
			for j := 0; j < width; j++ {
				ch := base%c + j
				z := float64((x[off+j]-mean)/den*gain[ch]) + bias[ch]
				if silu == 1 {
					z = z / (1 + math.Exp(-z))
				}
				y[off+j] = z
			}
		}
	}
	return visResult(y)
}

// Full attention with HWC-style packed heads. A query tile sees all
// keys. Score storage is at most 64 * 4096 doubles per call.
func visionAttention(a []Val) Val {
	q, k, v := visArray(a[0]), visArray(a[1]), visArray(a[2])
	heads, d, causal := visInt(a[3], 1, 32), visInt(a[4], 1, 256), visInt(a[5], 0, 1)
	c := heads * d
	nq, nk := len(q)/c, len(k)/c
	visNeed(len(q) == nq*c && len(k) == nk*c && len(v) == len(k) && nq <= 4096 && nk <= 4096 &&
		(causal == 0 || nq == nk) && 2*nq*nk*c <= visionWork)
	y := make([]float64, len(q))
	scores := make([]float64, min(64, nq)*nk)
	scale := math.Sqrt(float64(d))
	for h := 0; h < heads; h++ {
		for first := 0; first < nq; first += 64 {
			take := min(64, nq-first)
			start := first*c + h*d
			visMM(take, nk, d, q[start:], c, k[h*d:], c, scores, nk, true)
			for r := 0; r < take; r++ {
				row := scores[r*nk : (r+1)*nk]
				if causal == 1 {
					clear(row[first+r+1:])
					row = row[:first+r+1]
				}
				top := row[0]
				for _, z := range row {
					top = max(top, z)
				}
				sum := 0.0
				for j, z := range row {
					w := math.Exp((z - top) / scale)
					row[j] = w
					sum += w
				}
				for j := range row {
					row[j] /= sum
				}
			}
			visMM(take, d, nk, scores, nk, v[h*d:], c, y[start:], c, false)
		}
	}
	return visResult(y)
}

func visionAdd(a []Val) Val {
	x, b := visArray(a[0]), visArray(a[1])
	visNeed(len(x)%len(b) == 0)
	y := make([]float64, len(x))
	for i, z := range x {
		y[i] = z + b[i%len(b)]
	}
	return visResult(y)
}

func visionActivate(a []Val) Val {
	x := visArray(a[0])
	op := a[1].str()
	c := visInt(a[2], 1, 12288)
	visNeed(len(x)%c == 0)
	if op == "geglu" {
		visNeed(c%2 == 0)
		y := make([]float64, len(x)/2)
		for row := 0; row < len(x); row += c {
			for j := 0; j < c/2; j++ {
				t := x[row+c/2+j]
				y[row/2+j] = x[row+j] * (0.5 * t * math.Erfc(-t/math.Sqrt2))
			}
		}
		return visResult(y)
	}
	y := make([]float64, len(x))
	switch op {
	case "quickgelu":
		for i, z := range x {
			y[i] = z / (1 + math.Exp(-1.702*z))
		}
	case "silu":
		for i, z := range x {
			y[i] = z / (1 + math.Exp(-z))
		}
	case "relu":
		for i, z := range x {
			y[i] = max(0, z)
		}
	case "rgb8":
		for i, z := range x {
			y[i] = math.Floor(255*max(0, min(1, z)) + .5)
		}
	default:
		fail("vision: unknown activation")
	}
	return visResult(y)
}

func visionJoin(a []Val) Val {
	x, y := visArray(a[0]), visArray(a[1])
	c, d := visInt(a[2], 1, 8192), visInt(a[3], 1, 8192)
	n := len(x) / c
	visNeed(len(x) == n*c && len(y) == n*d && len(x)+len(y) <= visionMax)
	z := make([]float64, len(x)+len(y))
	for r := 0; r < n; r++ {
		row := z[r*(c+d) : (r+1)*(c+d)]
		copy(row, x[r*c:(r+1)*c])
		copy(row[c:], y[r*d:(r+1)*d])
	}
	return visResult(z)
}

// Nearest 2x over a contiguous band of source rows. A caller doing a
// tiled decoder is responsible for keeping the necessary halo.
func visionUp(a []Val) Val {
	x := visArray(a[0])
	h, w, c := visInt(a[1], 1, 512), visInt(a[2], 1, 512), visInt(a[3], 1, 4096)
	first, count := visInt(a[4], 0, h-1), visInt(a[5], 1, h)
	visNeed(len(x) == h*w*c && first+count <= h && 4*count*w*c <= visionMax)
	y := make([]float64, 4*count*w*c)
	for i := 0; i < count; i++ {
		row := y[4*i*w*c : 4*(i+1)*w*c]
		for j := 0; j < w; j++ {
			off := ((i+first)*w + j) * c
			copy(row[2*j*c:], x[off:off+c])
			copy(row[(2*j+1)*c:], x[off:off+c])
		}
		copy(row[2*w*c:], row[:2*w*c])
	}
	return visResult(y)
}
