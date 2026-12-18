package main

import (
	"math"
	"strings"
	"testing"
)

func TestGlazeWithheldSampleIndependence(t *testing.T) {
	const w, h = 93, 79
	src := make([]float64, w*h*3)
	for i := range src {
		src[i] = float64((i/3%w)*2 + i%3)
	}
	altered := append([]float64(nil), src...)
	for i := 0; i < w*h; i++ {
		if glazeBlind(i%w, i/w) {
			for j := 0; j < 3; j++ {
				altered[3*i+j] = 255 - src[3*i+j]
			}
		}
	}
	fit := func(a []float64) string { return (*glazeFit(a, w, h, 7).list())[0].str() }
	s := fit(src)
	if fit(altered) != s {
		t.Fatal("hidden pixels leaked into painting")
	}
	prev := math.Inf(1)
	for _, l := range []int{1, 3, 5, 7} {
		pixels := (*glazeRender(s, l).list())[2].arr()
		err := 0.
		for i, x := range pixels {
			if glazeBlind(i/3%w, i/3/w) {
				err += math.Abs(x - src[i])
			}
		}
		if err >= prev {
			t.Fatalf("no improvement at pass %d, %f >= %f", l, err, prev)
		}
		prev = err
	}
}
func TestGlazeInvalid(t *testing.T) {
	for _, s := range []string{"", "NXG1", "NXG1\x10\x00\x10\x00x", "NXG1\x10\x00\x10\x00" + strings.Repeat("\xff", 12)} {
		func() {
			defer func() {
				msg, ok := recover().(string)
				if !ok || !strings.HasPrefix(msg, "glaze:") {
					t.Fatal("expected glaze rejection")
				}
			}()
			glazeRender(s, 7)
		}()
	}
}
