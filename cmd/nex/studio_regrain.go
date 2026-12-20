package main

// studioRegrain moves luminance detail between views of the same material.
// The exposure estimate is normalized by the *visible* projected support.
// A hole in the UV map contributes neither its black level nor its area.
func studioRegrain(base []float64, w, h int, texture []float64, tw, th int, field []float64, sigma float64) Val {
	planeDims(w, h, len(base), 3)
	planeDims(tw, th, len(texture), 3)
	if !(sigma >= .125 && sigma <= 32) {
		fail("invalid regrain scale")
	}
	for _, image := range [][]float64{base, texture} {
		for _, v := range image {
			if !(v >= 0 && v <= 255) {
				fail("invalid regrain intensity")
			}
		}
	}
	// A coordinate outside the texture must not enlarge the footprint
	// of an adjacent sample. Keep the common in-bounds path allocation free.
	if len(field) != len(base) {
		fail("invalid surface layout")
	}
	cloned := false
	for i := 0; i < len(field); i += 3 {
		u, v, a := field[i], field[i+1], field[i+2]
		if a > 0 && a <= 1 && (u < 0 || u > float64(tw) || v < 0 || v > float64(th)) {
			if !cloned {
				field = append([]float64(nil), field...)
				cloned = true
			}
			field[i+2] = 0
		}
	}
	// surfaceTransfer validates the chart, integrates the anisotropic
	// footprint, and returns its own copy. Reuse it for the final image.
	result := studioSurface(base, w, h, texture, tw, th, field)
	dst := result.arr()
	n := w * h
	diff, weight := make([]float64, n), make([]float64, n)
	for k := range diff {
		i := 3 * k
		weight[k] = field[i+2]
		diff[k] = float64(.299*(dst[i]-base[i])) + float64(.587*(dst[i+1]-base[i+1])) + float64(.114*(dst[i+2]-base[i+2]))
	}
	scratch := make([]float64, n)
	exposure, support := make([]float64, n), make([]float64, n)
	filterPlane(diff, scratch, exposure, w, h, sigma)
	filterPlane(weight, scratch, support, w, h, sigma)
	for k, a := range weight {
		if a == 0 {
			continue
		}
		i := 3 * k
		r, g, b := base[i], base[i+1], base[i+2]
		d := 0.
		if support[k] > 0 {
			d = diff[k] - float64(a*(exposure[k]/support[k]))
		}
		// One shared headroom limit leaves all pairwise differences intact.
		d = max(-min(r, g, b), min(d, 255-max(r, g, b)))
		dst[i], dst[i+1], dst[i+2] = r+d, g+d, b+d
	}
	return result
}
