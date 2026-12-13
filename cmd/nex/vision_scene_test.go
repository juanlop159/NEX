//go:build nexvision

package main

import (
	"math"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// Exercise the same numeric ABI used by NEX programs, without the native
// decoder, external assets, or a reference render from this implementation.
func vsArray(x ...float64) Val { return Val{K: 1, A: x} }
func vsList(x ...Val) Val      { return Val{K: 3, L: &x} }
func vsCamera() Val {
	return vsArray(0, 0, 3, 0, 0, 0, 90, 0, 90, .5, .5, 1, 3, 0, 1, 2, 0, 0, 0, 1)
}
func vsSphere(x, y, z, r, id float64) Val {
	return vsArray(0, x, y, z, 0, 1, 0, r, 0, 0, 0xffffff, 0, 1, 0, 0, 0, id)
}
func vsPlane() Val {
	return vsArray(2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0xffffff, 0, 1, 0, 0, 0, 42)
}
func vsTrace(w, h int, camera, objects, lights Val) []Val {
	return *visionTrace([]Val{number(float64(w)), number(float64(h)), vsArray(0, 0, 0), number(1), number(1), camera, objects, lights}).L
}
func vsCheck(t *testing.T, got []float64, want ...float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("length %d; want %d", len(got), len(want))
	}
	for i, x := range got {
		if math.IsNaN(x) || math.Abs(x-want[i]) > 1e-12 {
			t.Fatalf("channel %d: %v; want %v", i, got, want)
		}
	}
}

// A small silhouette far from the eye must retain its near face and normal.
// Subtracting squared world distances loses the radius at this scale.
func TestVisionSceneFarSphere(t *testing.T) {
	obj := vsSphere(0, 0, 0, .0001, 1)
	got := visionHit([]Val{vsArray(0, 0, 99999), vsArray(0, 0, -1), vsList(obj)})
	vsCheck(t, got.A, 1, 99999-.0001, 0, 0, 1)
}

func TestVisionSceneFarRing(t *testing.T) {
	ring := vsArray(1, 0, 0, 0, 0, 0, 1, .0002, .0001, .0001, 0xffffff, 0, 1, 0, 0, 0, 2)
	got := visionHit([]Val{vsArray(99999, 0, 0), vsArray(-1, 0, 0), vsList(ring)})
	vsCheck(t, got.A, 2, 99999-.0002, 1, 0, 0)
}

func TestVisionSceneShadow(t *testing.T) {
	light := vsList(vsArray(2, 0, 2, 0xffffff, 1, .5, 0))
	opaque := vsSphere(1.5, 0, 1.5, .2, 2)
	glass := vsSphere(.5, 0, .5, .2, 3)
	glass.A[14] = 1.5
	render := func(world ...Val) []float64 { return vsTrace(1, 1, vsCamera(), vsList(world...), light)[0].A }
	if render(vsPlane())[0] <= 0 || render(vsPlane(), glass)[0] <= 0 {
		t.Fatal("lamp must light the receiver")
	}
	beyondLamp := vsSphere(2.5, 0, 2.5, .2, 4)
	vsCheck(t, render(vsPlane(), glass, beyondLamp), render(vsPlane())...)
	vsCheck(t, render(vsPlane(), opaque), 0, 0, 0)
	vsCheck(t, render(vsPlane(), opaque, glass), 0, 0, 0)
}

func TestVisionSceneGeometry(t *testing.T) {
	for kernel, count := range map[string]int{"vision_trace": 8, "vision_hit": 3, "vision_points": 6} {
		if arities[kernel] != count || extraKernels[kernel] == nil {
			t.Fatalf("%s registration", kernel)
		}
	}
	sphere := vsSphere(0, 0, 0, 1, 7)
	ring := vsArray(1, 0, 0, 0, 0, 0, 1, 2, 1, .25, 0xffffff, 0, 1, 0, 0, 0, 9)
	eye, center, forward := vsArray(0, 0, 3), vsArray(0, 0, 0), vsArray(0, 0, -2)
	miss := []float64{0, 0, 0, 0, 0}
	for _, tc := range []struct {
		name        string
		o, d, world Val
		want        []float64
	}{
		{"nearest", eye, forward, vsList(vsPlane(), sphere), []float64{7, 2, 0, 0, 1}},
		{"inside", center, vsArray(3, 4, 0), vsList(sphere), []float64{7, 1, .6, .8, 0}},
		{"tangent", vsArray(1, 0, 3), forward, vsList(sphere), []float64{7, 3, 1, 0, 0}},
		{"behind", eye, vsArray(0, 0, 1), vsList(sphere), miss},
		{"plane", eye, forward, vsList(vsPlane()), []float64{42, 3, 0, 0, 1}},
		{"parallel", eye, vsArray(1, 0, 0), vsList(vsPlane()), miss},
		{"hole", eye, forward, vsList(ring), miss},
		{"cap", vsArray(1.5, 0, 3), forward, vsList(ring), []float64{9, 2.75, 0, 0, 1}},
		{"back", vsArray(0, 1.5, -3), vsArray(0, 0, 1), vsList(ring), []float64{9, 2.75, 0, 0, -1}},
		{"inner", center, vsArray(1, 0, 0), vsList(ring), []float64{9, 1, -1, 0, 0}},
		{"outer", vsArray(0, 3, 0), vsArray(0, -4, 0), vsList(ring), []float64{9, 1, 0, 1, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) { vsCheck(t, visionHit([]Val{tc.o, tc.d, tc.world}).A, tc.want...) })
	}
}

func TestVisionSceneLight(t *testing.T) {
	// At normal incidence with roughness one, GGX contributes 0.04/(4π)
	// and a white Lambertian receiver contributes 0.96/π.
	lamp := vsList(vsArray(0, 0, 2, 0xffffff, 1, .5, 0))
	out := vsTrace(1, 1, vsCamera(), vsList(vsPlane()), lamp)
	lit := 255 * math.Sqrt(.97/(math.Pi*4.25))
	vsCheck(t, out[0].A, lit, lit, lit)
	vsCheck(t, out[1].A, 0, 0, 0)
	vsCheck(t, out[2].A, 3)
	vsCheck(t, out[3].A, 42)

	sphere := vsSphere(0, 0, 0, 1, 7)
	sphere.A[10], sphere.A[13] = 0x804020, .25
	out = vsTrace(1, 1, vsCamera(), vsList(sphere), vsList())
	vsCheck(t, out[0].A, 64, 32, 16)
	vsCheck(t, out[2].A, 2)
	vsCheck(t, out[3].A, 7)
	cam := vsCamera()
	cam.A[19] = 0
	sphere.A[10], sphere.A[13] = 0xffffff, 2
	out = vsTrace(1, 1, cam, vsList(sphere), vsList())
	if x := out[0].A[0]; !(x > 210 && x < 255) {
		t.Fatalf("shoulder clipped %v", x)
	}
	vsCheck(t, out[1].A, 255*.945, 255*.945, 255*.945)
	vsCheck(t, out[2].A)
	vsCheck(t, out[3].A)
}

func TestVisionSceneTexture(t *testing.T) {
	// Bilinear interpolation takes place before display conversion.
	sky := vsArray(100, 0, 0, 0, 100, 0, 0, 0, 100, 100, 100, 100)
	out := *visionTrace([]Val{number(1), number(1), sky, number(2), number(2), vsCamera(), vsList(), vsList()}).L
	f := 100 / math.Sqrt2
	vsCheck(t, out[0].A, f, f, f)
	vsCheck(t, out[2].A, 0)
	vsCheck(t, out[3].A, 0)
	glass := vsSphere(0, 0, 0, 1, 1)
	glass.A[14] = 1.5
	out = *visionTrace([]Val{number(1), number(1), vsArray(50, 80, 90), number(1), number(1), vsCamera(), vsList(glass), vsList()}).L
	vsCheck(t, out[0].A, 50, 80, 90)

	sphere := vsSphere(0, 0, 0, 1, 7)
	sphere.A[13] = .25
	surface := vsArray(255, 0, 0, 0, 0, 255)
	render := func(yaw float64) []float64 {
		shape := vsList(sphere, number(2), number(1), surface, number(yaw))
		return vsTrace(1, 1, vsCamera(), vsList(shape), vsList())[0].A
	}
	vsCheck(t, render(0), 0, 0, 127.5)
	vsCheck(t, render(1), 0, 0, 127.5)
	vsCheck(t, render(-.5), 127.5, 0, 0)
	vsCheck(t, render(.25), 127.5/math.Sqrt2, 0, 127.5/math.Sqrt2)
	vsCheck(t, surface.A, 255, 0, 0, 0, 0, 255)
}

func TestVisionScenePoints(t *testing.T) {
	cam := vsCamera()
	dst, depth := make([]float64, 9*9*3), make([]float64, 9*9)
	point := vsArray(0, 0, 0, .4, 0xff0000, 1)
	render := func() []float64 {
		return visionPoints([]Val{number(9), number(9), vsArray(dst...), vsArray(depth...), cam, vsList(point)}).A
	}
	const center = 3 * (4*9 + 4)
	pixels := render()
	vsCheck(t, pixels[center:center+3], 127.5, 0, 0)
	if !slices.Equal(dst, make([]float64, len(dst))) {
		t.Fatal("composite mutated its input")
	}
	depth[40] = 2
	vsCheck(t, render()[center:center+3], 0, 0, 0)
	depth[40] = 0
	cam.A[12], cam.A[13] = 1, 1
	if value := render()[center]; !(value > 0 && value < 127.5) {
		t.Fatalf("defocused peak %v", value)
	}
	cam = vsCamera()
	point.A[0], point.A[1] = 2./3, 2./3
	pixels = render()
	if pixels[3*(3*9+5)] != slices.Max(pixels) || slices.Max(pixels) == 0 {
		t.Fatal("wrong world-to-image projection")
	}
	point.A[2] = 4
	vsCheck(t, render(), dst...)
}

func TestVisionSceneDeterminism(t *testing.T) {
	// Fixed camera samples must survive a change in scanline ownership.
	cam := vsCamera()
	cam.A[13], cam.A[14] = .03, 4
	water := vsPlane()
	water.A[2], water.A[5], water.A[6], water.A[15] = -1, 1, 0, .05
	objects := vsList(water, vsSphere(0, 0, 0, .7, 9))
	lamps := vsList(vsArray(2, 3, 1, 0xffcc77, 10, .25, .2))
	render := func() []Val { return vsTrace(31, 21, cam, objects, lamps) }
	original := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(original)
	first := render()
	runtime.GOMAXPROCS(4)
	second := render()
	for i, layer := range first {
		if !slices.Equal(layer.A, second[i].A) {
			t.Fatalf("worker-dependent layer %d", i)
		}
		for _, x := range layer.A {
			if math.IsInf(x, 0) || math.IsNaN(x) || x < 0 || i < 2 && x > 255 {
				t.Fatalf("invalid layer %d sample %v", i, x)
			}
		}
	}
	cam.A[16] = .25
	next := render()
	if slices.Equal(first[0].A, next[0].A) || !slices.Equal(first[2].A, next[2].A) || !slices.Equal(first[3].A, next[3].A) {
		t.Fatal("waves should animate shading while preserving depth and IDs")
	}
}

func TestVisionSceneReject(t *testing.T) {
	reject := func(name string, call func()) {
		t.Run(name, func(t *testing.T) {
			defer func() {
				cause := recover()
				msg, ok := cause.(string)
				if !ok || !strings.HasPrefix(msg, "vision scene:") {
					t.Fatalf("expected scene validation error, got %v", cause)
				}
			}()
			call()
		})
	}
	for name, tc := range map[string]struct {
		i int
		v float64
	}{
		"unknown shape": {0, 3}, "zero axis": {5, 0}, "NaN": {7, math.NaN()}, "infinity": {7, math.Inf(1)},
		"fractional color": {10, .5}, "zero roughness": {12, 0}, "invalid IOR": {14, 1}, "reserved ID": {16, 0},
	} {
		reject(name, func() {
			x := vsSphere(0, 0, 0, 1, 1)
			x.A[tc.i] = tc.v
			visionHit([]Val{vsArray(0, 0, 3), vsArray(0, 0, -1), vsList(x)})
		})
	}
	reject("zero ray", func() { visionHit([]Val{vsArray(0, 0, 3), vsArray(0, 0, 0), vsList()}) })
	reject("vertical camera", func() { cam := vsCamera(); cam.A[4], cam.A[5] = 1, 3; vsTrace(1, 1, cam, vsList(), vsList()) })
	reject("texture range", func() {
		shape := vsList(vsSphere(0, 0, 0, 1, 1), number(1), number(1), vsArray(0, 0, 256), number(0))
		vsTrace(1, 1, vsCamera(), vsList(shape), vsList())
	})
	repeat := func(x Val, n int) Val {
		entries := make([]Val, n)
		for i := range entries {
			entries[i] = x
		}
		return vsList(entries...)
	}
	sphere := vsSphere(0, 0, 0, 1, 1)
	light := vsArray(1, 1, 1, 0xabcdef, 1, .5, 0)
	reject("shape count", func() { vsTrace(1, 1, vsCamera(), repeat(sphere, 129), vsList()) })
	reject("light count", func() { vsTrace(1, 1, vsCamera(), vsList(), repeat(light, 9)) })
	reject("sample budget", func() {
		cam := vsCamera()
		cam.A[14] = 64
		vsTrace(501, 500, cam, vsList(), vsList())
	})
	reject("work budget", func() {
		cam := vsCamera()
		cam.A[14], cam.A[15] = 64, 8
		vsTrace(80, 80, cam, repeat(sphere, 128), repeat(light, 8))
	})
	points := func(red, depth float64, particles Val) {
		visionPoints([]Val{number(1), number(1), vsArray(red, 0, 0), vsArray(depth), vsCamera(), particles})
	}
	reject("point count", func() { points(0, 0, repeat(vsArray(0, 0, 0, .1, 0xffffff, 1), 8193)) })
	reject("point radius", func() { points(0, 0, vsList(vsArray(0, 0, 0, 0, 0xffffff, 1))) })
	reject("negative channel", func() { points(-1, 0, vsList()) })
	reject("overflow channel", func() { points(256, 0, vsList()) })
	reject("negative depth", func() { points(0, -1, vsList()) })
	reject("beyond far plane", func() { points(0, 100001, vsList()) })
}
