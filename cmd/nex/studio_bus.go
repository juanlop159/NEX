package main

import "math"

// stereoBus places clips on one new stereo bus in submission order. A
// placement is [clip index, offset in frames, left gain, right gain].
// Do not reorder by offset: sample addition is not associative.
func stereoBus(frames int, clips, events []Val) Val {
	if frames < 0 || frames > 8000000 || len(events) > 65536 {
		fail("invalid audio bus size")
	}
	for _, c := range clips {
		if len(c.arr())%2 != 0 {
			fail("audio bus requires stereo clips")
		}
	}
	out := make([]float64, frames*2)
	work := 0
	for _, item := range events {
		e := item.arr()
		if len(e) != 4 || !(e[0] >= 0 && e[0] < float64(len(clips)) && math.Trunc(e[0]) == e[0] &&
			e[1] >= 0 && e[1] <= float64(frames) && math.Trunc(e[1]) == e[1] &&
			math.Abs(e[2]) <= 16 && math.Abs(e[3]) <= 16) {
			fail("invalid audio bus event")
		}
		src := clips[int(e[0])].A
		dst := out[2*int(e[1]):]
		n := min(len(src), len(dst))
		work += n / 2
		if work > 256000000 {
			fail("audio bus work limit exceeded")
		}
		addStereo(dst[:n], src[:n], e[2], e[3])
	}
	return Val{A: out, K: 1}
}

func addStereoScalar(dst, src []float64, left, right float64) {
	for i := 0; i < len(src); i += 2 {
		dst[i] += src[i] * left
		dst[i+1] += src[i+1] * right
	}
}
