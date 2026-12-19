package main

import (
	"encoding/binary"
	"math"
)

// Orthographic rasterization at pixel centers. Each output record holds
// the winning one-based triangle number, z, and any vertex attributes.
// The fixed grid makes shared-edge decisions independent of winding.
const triGrid int64 = 1024

type screenPoint struct {
	x, y int64
	base int
}

func triEdge(a, b screenPoint, x, y int64) int64 {
	return (b.x-a.x)*(y-a.y) - (b.y-a.y)*(x-a.x)
}

// In y-down coordinates a top or left edge is inclusive.
func triBias(a, b screenPoint) int64 {
	if b.y < a.y || (a.y == b.y && b.x > a.x) {
		return 0
	}
	return 1
}

func studioRaster(width, height int, vertices []float64, stride int, indices []float64) Val {
	if width < 1 || height < 1 || width > 8192 || height > 8192 || stride < 3 || stride > 18 ||
		width*height*(stride-1) > 16777216 || len(vertices)%stride != 0 ||
		len(vertices) > 8388608 || len(indices)%3 != 0 || len(indices) > 3145728 {
		fail("invalid raster layout")
	}
	points := make([]screenPoint, len(vertices)/stride)
	for i := range points {
		base := i * stride
		v := vertices[base : base+stride]
		if !(math.Abs(v[0]) <= 100000 && math.Abs(v[1]) <= 100000) {
			fail("invalid raster coordinate")
		}
		for _, f := range v[2:] {
			if !(math.Abs(f) <= 1e12) {
				fail("invalid raster attribute")
			}
		}
		points[i] = screenPoint{int64(math.Round(v[0] * float64(triGrid))), int64(math.Round(v[1] * float64(triGrid))), base}
	}
	for _, i := range indices {
		if !(i >= 0 && i < float64(len(points)) && math.Trunc(i) == i) {
			fail("invalid raster index")
		}
	}
	channels := stride - 1
	pixels := make([]float64, width*height*channels)
	var work int64
	for t := 0; t < len(indices); t += 3 {
		a, b, c := points[int(indices[t])], points[int(indices[t+1])], points[int(indices[t+2])]
		area := triEdge(a, b, c.x, c.y)
		if area == 0 {
			continue
		}
		if area < 0 {
			b, c = c, b
			area = -area
		}
		x0 := max(0, int(min(a.x, b.x, c.x)>>10))
		x1 := min(width-1, int(max(a.x, b.x, c.x)>>10))
		y0 := max(0, int(min(a.y, b.y, c.y)>>10))
		y1 := min(height-1, int(max(a.y, b.y, c.y)>>10))
		if x1 < x0 || y1 < y0 {
			continue
		}
		work += int64((x1-x0+1)*(y1-y0+1)) * int64(channels)
		if work > 256000000 {
			fail("raster work limit exceeded")
		}
		p, q, r := triBias(b, c), triBias(c, a), triBias(a, b)
		dx, dy, dz := (b.y-c.y)*triGrid, (c.y-a.y)*triGrid, (a.y-b.y)*triGrid
		inv := 1 / float64(area)
		ax := int64(x0)*triGrid + triGrid/2
		for y := y0; y <= y1; y++ {
			ay := int64(y)*triGrid + triGrid/2
			u, v := triEdge(b, c, ax, ay), triEdge(c, a, ax, ay)
			w := area - u - v
			off := (y*width + x0) * channels
			for x := x0; x <= x1; x++ {
				if u >= p && v >= q && w >= r {
					// Difference form preserves a constant attribute exactly.
					f, g := float64(v)*inv, float64(w)*inv
					z := vertices[a.base+2]
					z += (vertices[b.base+2]-z)*f + (vertices[c.base+2]-z)*g
					dst := pixels[off : off+channels]
					if dst[0] == 0 || z > dst[1] {
						dst[0], dst[1] = float64(t/3+1), z
						for k := 3; k < stride; k++ {
							h := vertices[a.base+k]
							dst[k-1] = h + (vertices[b.base+k]-h)*f + (vertices[c.base+k]-h)*g
						}
					}
				}
				u += dx
				v += dy
				w += dz
				off += channels
			}
		}
	}
	return Val{K: 1, A: pixels}
}

// tensor_pack_f32 encodes finite numeric arrays for binary exchange.
// Reject overflow instead of exporting a nonfinite value.
func packFloat32(data []float64) Val {
	if len(data) > 16777216 {
		fail("tensor_pack_f32: too many elements")
	}
	buf := make([]byte, 4*len(data))
	for i, x := range data {
		value := float32(x)
		if !(float32(-math.MaxFloat32) <= value && value <= math.MaxFloat32) {
			fail("tensor_pack_f32: nonfinite value")
		}
		binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(value))
	}
	return stringval(string(buf))
}
