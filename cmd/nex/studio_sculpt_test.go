package main

import (
	"encoding/binary"
	"math"
	"strings"
	"testing"
)

func TestSculptDepthOrder(t *testing.T) {
	// The near face covers the far one, irrespective of submission order.
	view := scView{16, 16, 8, 8, 8, scAxes(0, 0)}
	m := scMesh{pos: []scVec{{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}, {-1, -1, .5}, {1, -1, .5}, {0, 1, .5}},
		tri: [][3]int{{0, 1, 2}, {3, 4, 5}}}
	for i := 0; i < 2; i++ {
		z := view.draw(m, nil)
		if z[8*16+8] != .5 || z[0] != -4 {
			t.Fatal("depth or coverage")
		}
		m.tri[0], m.tri[1] = m.tri[1], m.tri[0]
	}
}

func TestSculptReject(t *testing.T) {
	b := make([]byte, 42)
	copy(b, "NXM1")
	binary.LittleEndian.PutUint32(b[4:], 3)
	binary.LittleEndian.PutUint32(b[8:], 1)
	binary.LittleEndian.PutUint32(b[30:], 0xffffffff)
	for _, test := range []struct {
		data  string
		scale float64
		msg   string
	}{
		{"", 1, "invalid NXM1"}, {string(b[:41]), 1, "invalid mesh size"},
		{string(b), 1, "bad index"}, {string(b), math.NaN(), "invalid control"},
	} {
		t.Run(test.msg, func(t *testing.T) {
			defer func() {
				s, ok := recover().(string)
				if !ok || !strings.Contains(s, "sculpt: "+test.msg) {
					t.Fatalf("unexpected failure %q", s)
				}
			}()
			sculptImage(test.data, 16, 16, []float64{0, 0, test.scale, 0, 0, 0, 0, 1})
		})
	}
}
