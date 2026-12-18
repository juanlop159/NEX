package main

import (
	"encoding/binary"
	"math"
)

// NXG1 is a reference-fitted 2D painting, not a 3D mesh. Every mark is
// an additive signed RGB correction with a compact biquadratic footprint.
// Storing only marks permits replay with no access to the target.
var glazeRadii = [...]int{80, 40, 20, 10, 6, 4, 3}

const glazeHeader = 8
const glazeRecord = 12
const glazeLimit = 600000

type glazeTap struct {
	x, y   int
	weight float64
}
type glazeBrushes [5][]glazeTap

func glazeBrush(r int) glazeBrushes {
	var b glazeBrushes
	for id := range b {
		for y := -r; y <= r; y++ {
			for x := -r; x <= r; x++ {
				d := x*x + y*y
				switch id {
				case 1:
					d += 4 * y * y
				case 2:
					d += 4 * x * x
				case 3:
					d += 2 * (x + y) * (x + y)
				case 4:
					d += 2 * (x - y) * (x - y)
				}
				if d >= r*r {
					continue
				}
				u := 1 - float64(d)/float64(r*r)
				b[id] = append(b[id], glazeTap{x, y, u * u})
			}
		}
	}
	return b
}

// Reserve one pixel per 2x2 cell. It cannot affect positions, orientation,
// stopping decisions, or pigment. Keep the split independent of colors.
func glazeBlind(x, y int) bool {
	u, v := uint32(x>>1), uint32(y>>1)
	m := (u * 0x9e3779b9) ^ (v * 0x85ebca6b)
	m ^= m >> 16
	return m&3 == uint32((x&1)+2*(y&1))
}
func glazeCanvas(w, h int) []float64 {
	if w < 16 || h < 16 || w > 2048 || h > 2048 || w*h > 2200000 {
		fail("glaze: dimensions")
	}
	c := make([]float64, 3*w*h)
	for i := range c {
		c[i] = 128
	}
	return c
}
func glazeDo(c []float64, w, h, x, y int, b []glazeTap, d [3]int16) {
	for _, p := range b {
		u, v := x+p.x, y+p.y
		if u < 0 || u >= w || v < 0 || v >= h {
			continue
		}
		k := 3 * (v*w + u)
		for j := range d {
			c[k+j] += float64(d[j]) * (p.weight / 16)
		}
	}
}

// Fit coherent structures instead of placing a narrow pigment spike
// on an isolated speck of noise. The tent filter ignores all blind pixels.
// A symmetric neighborhood makes the estimate valid at withheld sites too.
func glazeStructure(rgb []float64, w, h, radius int) []float64 {
	out := make([]float64, len(rgb))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var sum [3]float64
			weight := 0.
			for dy := -radius; dy <= radius; dy++ {
				for dx := -radius; dx <= radius; dx++ {
					u, v := x+dx, y+dy
					if u < 0 || u >= w || v < 0 || v >= h || glazeBlind(u, v) {
						continue
					}
					k := 3 * (v*w + u)
					f := float64((radius + 1 - max(dx, -dx)) * (radius + 1 - max(dy, -dy)))
					for j := range sum {
						sum[j] += rgb[k+j] * f
					}
					weight += f
				}
			}
			for j := range sum {
				out[3*(y*w+x)+j] = sum[j] / weight
			}
		}
	}
	return out
}

func glazeFit(src []float64, w, h, passes int) Val {
	if passes < 1 || passes > len(glazeRadii) {
		fail("glaze: pass count")
	}
	canvas := glazeCanvas(w, h)
	if len(src) != len(canvas) {
		fail("glaze: input length")
	}
	for _, v := range src {
		if !(v >= 0 && v <= 255) {
			fail("glaze: RGB range")
		}
	}
	le := binary.LittleEndian
	data := le.AppendUint16([]byte("NXG1"), uint16(w))
	data = le.AppendUint16(data, uint16(h))
	counts := make([]float64, passes)
	// Separate broad value masses from fine texture. Start on a smooth
	// support, then resolve smaller features only at the matching scale.
	fine := glazeStructure(src, w, h, 2)
	src = glazeStructure(fine, w, h, 4)
	for level, r := range glazeRadii[:passes] {
		if r <= 4 {
			src = fine
		}
		brushes := glazeBrush(r)
		step := max(4, r)
		if r == 3 {
			step = 3
		}
		// Shift the grid to revisit seams on the second sweep.
		sweeps := 2
		if r <= 6 {
			sweeps = 1
		}
		for sweep := 0; sweep < sweeps; sweep++ {
			for y0 := -sweep * (step / 2); y0 < h; y0 += step {
				for x0 := -sweep * (step / 2); x0 < w; x0 += step {
					peak := 0.
					x, y := -1, -1
					for j := max(0, y0); j < min(h, y0+step); j++ {
						for i := max(0, x0); i < min(w, x0+step); i++ {

							k := 3 * (j*w + i)
							a, b, c := src[k]-canvas[k], src[k+1]-canvas[k+1], src[k+2]-canvas[k+2]
							e := a*a + b*b + c*c
							if e > peak {
								peak = e
								x, y = i, j
							}
						}
					}
					if x < 0 {
						continue
					}
					best, gain := -1, 0.
					var delta [3]int16
					// Least squares for each candidate. Evaluate the actual quantized
					// pigment, accepting only a strict drop in RGB squared error.
					for id, b := range brushes {
						var sum [3]float64
						denom := 0.
						for _, t := range b {
							u, v := x+t.x, y+t.y
							if u < 0 || u >= w || v < 0 || v >= h {
								continue
							}
							k := 3 * (v*w + u)
							for j := range sum {
								sum[j] += (src[k+j] - canvas[k+j]) * t.weight
							}
							denom += t.weight * t.weight
						}
						var d [3]int16
						improvement := 0.
						for j, z := range sum {
							d[j] = int16(math.Round(min(255., max(-255., .87*z/denom)) * 16))
							f := float64(d[j]) / 16
							improvement += f * (2*z - f*denom)
						}
						if improvement > gain {
							best = id
							gain = improvement
							delta = d
						}
					}
					if best < 0 {
						continue
					}
					if len(data) >= glazeHeader+glazeLimit*glazeRecord {
						fail("glaze: mark budget")
					}
					glazeDo(canvas, w, h, x, y, brushes[best], delta)
					data = le.AppendUint16(data, uint16(x))
					data = le.AppendUint16(data, uint16(y))
					data = append(data, byte(level), byte(best))
					for _, d := range delta {
						data = le.AppendUint16(data, uint16(d))
					}
				}
			}
		}
		counts[level] = float64((len(data) - glazeHeader) / glazeRecord)
	}
	return listOf(stringval(string(data)), arrVal(counts))
}

func glazeRender(data string, passes int) Val {
	if len(data) < glazeHeader || len(data) > glazeHeader+glazeRecord*glazeLimit || data[:4] != "NXG1" || (len(data)-glazeHeader)%glazeRecord != 0 || passes < 1 || passes > len(glazeRadii) {
		fail("glaze: invalid painting")
	}
	le := binary.LittleEndian
	b := []byte(data)
	w, h := int(le.Uint16(b[4:])), int(le.Uint16(b[6:]))
	c := glazeCanvas(w, h)
	level := -1
	var brushes glazeBrushes
	budget := int64(350000000)
	for k := glazeHeader; k < len(b); k += glazeRecord {
		x, y := int(le.Uint16(b[k:])), int(le.Uint16(b[k+2:]))
		l, id := int(b[k+4]), int(b[k+5])
		if x >= w || y >= h || l < level || l >= len(glazeRadii) || id >= len(brushes) {
			fail("glaze: invalid mark")
		}
		if l != level {
			level = l
			brushes = glazeBrush(glazeRadii[l])
		}
		budget -= int64(len(brushes[id]))
		if budget < 0 {
			fail("glaze: paint budget")
		}
		var d [3]int16
		for i := range d {
			d[i] = int16(le.Uint16(b[k+6+2*i:]))
			if d[i] < -4080 || d[i] > 4080 {
				fail("glaze: pigment")
			}
		}
		if l < passes {
			glazeDo(c, w, h, x, y, brushes[id], d)
		}
	}
	for i, v := range c {
		c[i] = math.Round(min(255., max(0., v)))
	}
	return listOf(number(float64(w)), number(float64(h)), arrVal(c))
}
