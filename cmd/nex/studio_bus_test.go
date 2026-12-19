package main

import (
	"math"
	"math/rand"
	"testing"
)

func busArray(data ...float64) Val { return Val{K: 1, A: data} }

func TestBusMatchesSequential(t *testing.T) {
	rng := rand.New(rand.NewSource(227))
	for frames := 0; frames <= 131; frames++ {
		clips := make([]Val, 9)
		for j := range clips {
			x := make([]float64, 2*rng.Intn(240))
			for i := range x {
				x[i] = rng.NormFloat64()
			}
			clips[j] = busArray(x...)
		}
		want := busArray(make([]float64, 2*frames)...)
		events := make([]Val, 0, 20)
		for i := 0; i < 20; i++ {
			j := rng.Intn(len(clips))
			k := rng.Intn(frames + 1)
			l, r := rng.Float64()*32-16, rng.Float64()*32-16
			events = append(events, busArray(float64(j), float64(k), l, r))
			want = voiceBuiltin("audio_mix", []Val{want, clips[j], number(float64(k)), number(l), number(r)})
		}
		got := stereoBus(frames, clips, events)
		if len(got.A) != 2*frames {
			t.Fatalf("length %d", frames)
		}
		for i, y := range want.A {
			if math.Float64bits(got.A[i]) != math.Float64bits(y) {
				t.Fatalf("frames %d sample %d: %.17g != %.17g", frames, i, got.A[i], y)
			}
		}
	}
}

func TestBusBadEvents(t *testing.T) {
	failures := 0
	check := func(frames int, clips, events []Val) {
		t.Helper()
		defer func() {
			r := recover()
			if _, ok := r.(string); !ok {
				t.Fatalf("expected validation error, got %v", r)
			}
			failures++
		}()
		stereoBus(frames, clips, events)
	}
	check(-1, nil, nil)
	check(8000001, nil, nil)
	check(8, []Val{busArray(0)}, nil)
	check(8, nil, make([]Val, 65537))
	clips := []Val{busArray(.5, -.5)}
	for _, event := range []Val{
		number(0), busArray(0, 0, 0), busArray(-1, 0, 0, 0), busArray(.5, 0, 0, 0),
		busArray(1, 0, 0, 0), busArray(0, -1, 0, 0), busArray(0, 1.5, 0, 0), busArray(0, 9, 0, 0),
		busArray(0, 0, math.NaN(), 1), busArray(0, 0, 1, math.Inf(-1)), busArray(0, 0, 16.001, 0),
	} {
		check(8, clips, []Val{event})
	}
	if failures != 15 {
		t.Fatal(failures)
	}
}

func TestBusRepetitionAndOwnership(t *testing.T) {
	clip := busArray(1, -1, .3, .5)
	val := stereoBus(2, []Val{clip}, []Val{busArray(0, 0, 16, -16), busArray(0, 1, 1, 1)})
	if val.A[0] != 16 || val.A[1] != 16 || val.A[2] != 5.8 || val.A[3] != -9 {
		t.Fatal(val.A)
	}
	val.A[0] = 0
	if clip.A[0] != 1 {
		t.Fatal("input mutated")
	}
}

func BenchmarkBus(b *testing.B) {
	clip := busArray(make([]float64, 48000)...)
	clips := []Val{clip}
	events := make([]Val, 128)
	for j := range events {
		events[j] = busArray(0, float64(j*25793%672000), .12, .16)
	}
	for _, batch := range []bool{false, true} {
		name := "serial"
		if batch {
			name = "bus"
		}
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if batch {
					stereoBus(672000, clips, events)
					continue
				}
				dst := busArray(make([]float64, 2*672000)...)
				for _, e := range events {
					dst = voiceBuiltin("audio_mix", []Val{dst, clip, number(e.A[1]), number(e.A[2]), number(e.A[3])})
				}
			}
		})
	}
}
