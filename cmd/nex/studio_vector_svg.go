package main

// SVG: a reader for a stated subset and a writer. What the reader does not understand it refuses, with the element
// or property named; it never skips it silently. A scene is a NEX list [width, height, items]; each item is a list:
//
//	[0 opacity]                                   begin a group (composited as a unit, then blended with this opacity)
//	[1]                                           end the group
//	[2 path ctm fill_rule fill fill_opacity stroke stroke_opacity width join cap miter dashes dash_offset]
//
// A paint is a paint array of vec_fill (an empty array means none); the gradient matrices of a paint map gradient
// space to the element's user space, and ctm maps user space to the canvas.

import (
	"bytes"
	"encoding/xml"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

const (
	svgMaxBytes    = 16 << 20
	svgMaxDepth    = 64
	svgMaxElements = 200000
)

type svgNode struct {
	name     string
	attr     map[string]string
	children []*svgNode
}

func svgParseTree(src string) *svgNode {
	if len(src) > svgMaxBytes {
		fail("svg: the file is larger than %d bytes", svgMaxBytes)
	}
	dec := xml.NewDecoder(strings.NewReader(src))
	dec.Strict = true
	var root *svgNode
	var stack []*svgNode
	count := 0
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			break
		}
		if err != nil {
			fail("svg: not well-formed XML: %v", err)
		}
		switch t := tok.(type) {
		case xml.Directive:
			up := strings.ToUpper(string(t))
			if strings.Contains(up, "ENTITY") {
				fail("svg: entity declarations are not supported")
			}
		case xml.StartElement:
			count++
			if count > svgMaxElements {
				fail("svg: more than %d elements", svgMaxElements)
			}
			if len(stack) >= svgMaxDepth {
				fail("svg: nesting deeper than %d", svgMaxDepth)
			}
			n := &svgNode{name: t.Name.Local, attr: map[string]string{}}
			if t.Name.Space != "http://www.w3.org/2000/svg" && t.Name.Space != "" {
				n.name = "{foreign}" + t.Name.Local
			}
			for _, a := range t.Attr {
				if a.Name.Space == "" || a.Name.Space == "http://www.w3.org/1999/xlink" {
					n.attr[a.Name.Local] = a.Value
				}
			}
			if len(stack) == 0 {
				if root != nil {
					fail("svg: more than one root element")
				}
				root = n
			} else {
				p := stack[len(stack)-1]
				p.children = append(p.children, n)
			}
			stack = append(stack, n)
		case xml.EndElement:
			stack = stack[:len(stack)-1]
		}
	}
	if root == nil {
		fail("svg: no root element")
	}
	if root.name != "svg" {
		fail("svg: the root element is <%s>, not <svg>", root.name)
	}
	return root
}

// ---- colours ------------------------------------------------------------------------------------------------------

var svgNamedColors = func() map[string][3]float64 {
	const t = "aliceblue f0f8ff antiquewhite faebd7 aqua 00ffff aquamarine 7fffd4 azure f0ffff beige f5f5dc bisque ffe4c4 black 000000 blanchedalmond ffebcd blue 0000ff blueviolet 8a2be2 brown a52a2a burlywood deb887 cadetblue 5f9ea0 chartreuse 7fff00 chocolate d2691e coral ff7f50 cornflowerblue 6495ed cornsilk fff8dc crimson dc143c cyan 00ffff darkblue 00008b darkcyan 008b8b darkgoldenrod b8860b darkgray a9a9a9 darkgreen 006400 darkgrey a9a9a9 darkkhaki bdb76b darkmagenta 8b008b darkolivegreen 556b2f darkorange ff8c00 darkorchid 9932cc darkred 8b0000 darksalmon e9967a darkseagreen 8fbc8f darkslateblue 483d8b darkslategray 2f4f4f darkslategrey 2f4f4f darkturquoise 00ced1 darkviolet 9400d3 deeppink ff1493 deepskyblue 00bfff dimgray 696969 dimgrey 696969 dodgerblue 1e90ff firebrick b22222 floralwhite fffaf0 forestgreen 228b22 fuchsia ff00ff gainsboro dcdcdc ghostwhite f8f8ff gold ffd700 goldenrod daa520 gray 808080 grey 808080 green 008000 greenyellow adff2f honeydew f0fff0 hotpink ff69b4 indianred cd5c5c indigo 4b0082 ivory fffff0 khaki f0e68c lavender e6e6fa lavenderblush fff0f5 lawngreen 7cfc00 lemonchiffon fffacd lightblue add8e6 lightcoral f08080 lightcyan e0ffff lightgoldenrodyellow fafad2 lightgray d3d3d3 lightgreen 90ee90 lightgrey d3d3d3 lightpink ffb6c1 lightsalmon ffa07a lightseagreen 20b2aa lightskyblue 87cefa lightslategray 778899 lightslategrey 778899 lightsteelblue b0c4de lightyellow ffffe0 lime 00ff00 limegreen 32cd32 linen faf0e6 magenta ff00ff maroon 800000 mediumaquamarine 66cdaa mediumblue 0000cd mediumorchid ba55d3 mediumpurple 9370db mediumseagreen 3cb371 mediumslateblue 7b68ee mediumspringgreen 00fa9a mediumturquoise 48d1cc mediumvioletred c71585 midnightblue 191970 mintcream f5fffa mistyrose ffe4e1 moccasin ffe4b5 navajowhite ffdead navy 000080 oldlace fdf5e6 olive 808000 olivedrab 6b8e23 orange ffa500 orangered ff4500 orchid da70d6 palegoldenrod eee8aa palegreen 98fb98 paleturquoise afeeee palevioletred db7093 papayawhip ffefd5 peachpuff ffdab9 peru cd853f pink ffc0cb plum dda0dd powderblue b0e0e6 purple 800080 rebeccapurple 663399 red ff0000 rosybrown bc8f8f royalblue 4169e1 saddlebrown 8b4513 salmon fa8072 sandybrown f4a460 seagreen 2e8b57 seashell fff5ee sienna a0522d silver c0c0c0 skyblue 87ceeb slateblue 6a5acd slategray 708090 slategrey 708090 snow fffafa springgreen 00ff7f steelblue 4682b4 tan d2b48c teal 008080 thistle d8bfd8 tomato ff6347 turquoise 40e0d0 violet ee82ee wheat f5deb3 white ffffff whitesmoke f5f5f5 yellow ffff00 yellowgreen 9acd32"
	f := strings.Fields(t)
	m := map[string][3]float64{}
	for i := 0; i+1 < len(f); i += 2 {
		v, _ := strconv.ParseUint(f[i+1], 16, 32)
		m[f[i]] = [3]float64{float64(v >> 16 & 255), float64(v >> 8 & 255), float64(v & 255)}
	}
	return m
}()

type svgColor struct {
	rgb [3]float64
	a   float64
}

func svgParseColor(s string, current svgColor) (svgColor, bool) {
	s = strings.TrimSpace(s)
	l := strings.ToLower(s)
	switch {
	case l == "currentcolor":
		return current, true
	case l == "transparent":
		return svgColor{[3]float64{0, 0, 0}, 0}, true
	case strings.HasPrefix(l, "#"):
		h := l[1:]
		for _, c := range h {
			if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
				return svgColor{}, false
			}
		}
		switch len(h) {
		case 3, 4:
			var v [4]float64
			v[3] = 255
			for i := 0; i < len(h); i++ {
				x, _ := strconv.ParseUint(string(h[i]), 16, 8)
				v[i] = float64(x * 17)
			}
			return svgColor{[3]float64{v[0], v[1], v[2]}, v[3] / 255}, true
		case 6, 8:
			var v [4]float64
			v[3] = 255
			for i := 0; i < len(h)/2; i++ {
				x, _ := strconv.ParseUint(h[2*i:2*i+2], 16, 8)
				v[i] = float64(x)
			}
			return svgColor{[3]float64{v[0], v[1], v[2]}, v[3] / 255}, true
		}
		return svgColor{}, false
	case strings.HasPrefix(l, "rgb(") || strings.HasPrefix(l, "rgba("):
		i := strings.IndexByte(l, '(')
		j := strings.LastIndexByte(l, ')')
		if j < i {
			return svgColor{}, false
		}
		parts := strings.FieldsFunc(l[i+1:j], func(r rune) bool { return r == ',' || r == ' ' || r == '/' })
		if len(parts) != 3 && len(parts) != 4 {
			return svgColor{}, false
		}
		var c svgColor
		c.a = 1
		for k, pt := range parts {
			pct := strings.HasSuffix(pt, "%")
			x, e := strconv.ParseFloat(strings.TrimSuffix(pt, "%"), 64)
			if e != nil || math.IsNaN(x) || math.IsInf(x, 0) {
				return svgColor{}, false
			}
			if k < 3 {
				if pct {
					x = x * 255 / 100
				}
				c.rgb[k] = math.Min(255, math.Max(0, math.Round(x)))
			} else {
				if pct {
					x /= 100
				}
				c.a = math.Min(1, math.Max(0, x))
			}
		}
		return c, true
	}
	if v, ok := svgNamedColors[l]; ok {
		return svgColor{v, 1}, true
	}
	return svgColor{}, false
}

// ---- lengths, transforms ------------------------------------------------------------------------------------------

// svgLen parses a length. pctOf is the reference for percentages (0 = percentages not allowed here).
func svgLen(s string, pctOf float64, what string) float64 {
	s = strings.TrimSpace(s)
	if s == "" {
		fail("svg: empty %s", what)
	}
	units := []struct {
		suf string
		k   float64
	}{{"px", 1}, {"pt", 96.0 / 72}, {"pc", 16}, {"mm", 96 / 25.4}, {"cm", 96 / 2.54}, {"in", 96}, {"%", 0}}
	k := 1.0
	body := s
	for _, u := range units {
		if strings.HasSuffix(strings.ToLower(s), u.suf) {
			body = s[:len(s)-len(u.suf)]
			k = u.k
			if u.suf == "%" {
				if pctOf == 0 {
					fail("svg: a percentage is not supported for %s (%q)", what, s)
				}
				k = pctOf / 100
			}
			break
		}
	}
	x, e := strconv.ParseFloat(strings.TrimSpace(body), 64)
	if e != nil || math.IsNaN(x) || math.IsInf(x, 0) {
		fail("svg: %s is not a length I support: %q (px, pt, pc, mm, cm, in or a plain number)", what, s)
	}
	return x * k
}

func svgNums(s string, what string) []float64 {
	d := &dscan{s: s}
	var out []float64
	for {
		d.ws()
		if d.i >= len(d.s) {
			return out
		}
		x, ok := d.number()
		if !ok {
			fail("svg: %s: a number was expected at %q", what, s[d.i:])
		}
		out = append(out, x)
	}
}

func svgTransform(s string) vmat {
	m := vIdentity
	s = strings.TrimSpace(s)
	for len(s) > 0 {
		i := strings.IndexByte(s, '(')
		j := strings.IndexByte(s, ')')
		if i < 0 || j < i {
			fail("svg: bad transform %q", s)
		}
		name := strings.TrimSpace(strings.Trim(s[:i], ", \t\n\r"))
		v := svgNums(s[i+1:j], "transform")
		var t vmat
		switch name {
		case "matrix":
			if len(v) != 6 {
				fail("svg: matrix() takes 6 numbers")
			}
			copy(t[:], v)
		case "translate":
			if len(v) == 1 {
				v = append(v, 0)
			}
			if len(v) != 2 {
				fail("svg: translate() takes 1 or 2 numbers")
			}
			t = vmat{1, 0, 0, 1, v[0], v[1]}
		case "scale":
			if len(v) == 1 {
				v = append(v, v[0])
			}
			if len(v) != 2 {
				fail("svg: scale() takes 1 or 2 numbers")
			}
			t = vmat{v[0], 0, 0, v[1], 0, 0}
		case "rotate":
			if len(v) != 1 && len(v) != 3 {
				fail("svg: rotate() takes 1 or 3 numbers")
			}
			a := v[0] * math.Pi / 180
			c, sn := math.Cos(a), math.Sin(a)
			t = vmat{c, sn, -sn, c, 0, 0}
			if len(v) == 3 {
				t = vmat{1, 0, 0, 1, v[1], v[2]}.mul(t).mul(vmat{1, 0, 0, 1, -v[1], -v[2]})
			}
		case "skewX":
			if len(v) != 1 {
				fail("svg: skewX() takes 1 number")
			}
			t = vmat{1, 0, math.Tan(v[0] * math.Pi / 180), 1, 0, 0}
		case "skewY":
			if len(v) != 1 {
				fail("svg: skewY() takes 1 number")
			}
			t = vmat{1, math.Tan(v[0] * math.Pi / 180), 0, 1, 0, 0}
		default:
			fail("svg: unknown transform function %q", name)
		}
		m = m.mul(t)
		s = strings.TrimLeft(s[j+1:], ", \t\n\r")
	}
	for _, x := range m {
		if math.IsNaN(x) || math.IsInf(x, 0) || math.Abs(x) > vecMaxCoord {
			fail("svg: transform is not finite")
		}
	}
	return m
}

// ---- style --------------------------------------------------------------------------------------------------------

type svgPaintSpec struct {
	set  bool
	none bool
	ref  string // gradient id, "" for a plain colour
	col  svgColor
}

type svgStyle struct {
	fill, stroke           svgPaintSpec
	fillOpacity            float64
	strokeOpacity          float64
	fillRule               int
	width                  float64
	join, cap              int
	miter                  float64
	dashes                 []float64
	dashOff                float64
	color                  svgColor
	visible                bool
}

func svgDefaultStyle() svgStyle {
	return svgStyle{
		fill:        svgPaintSpec{set: true, col: svgColor{[3]float64{0, 0, 0}, 1}},
		stroke:      svgPaintSpec{set: true, none: true},
		fillOpacity: 1, strokeOpacity: 1, width: 1, miter: 4, visible: true,
		color: svgColor{[3]float64{0, 0, 0}, 1},
	}
}

var svgIgnoredProps = map[string]bool{
	"id": true, "class": true, "xmlns": true, "version": true, "xml:space": true, "lang": true, "role": true,
	"width": true, "height": true, "viewBox": true, "preserveAspectRatio": true, "x": true, "y": true, "x1": true, "y1": true,
	"x2": true, "y2": true, "cx": true, "cy": true, "r": true, "rx": true, "ry": true, "d": true, "points": true, "transform": true,
	"fx": true, "fy": true, "gradientUnits": true, "gradientTransform": true, "spreadMethod": true, "href": true, "offset": true,
	"opacity": true, "style": true, "stop-color": true, "stop-opacity": true, "text-rendering": true, "image-rendering": true,
	"color-rendering": true, "color-interpolation": true, "enable-background": true, "overflow": true, "baseProfile": true,
	"fr": true, "xmlns:xlink": true,
}

func svgOpacity(s string) float64 {
	s = strings.TrimSpace(s)
	k := 1.0
	if strings.HasSuffix(s, "%") {
		s = s[:len(s)-1]
		k = 0.01
	}
	x, e := strconv.ParseFloat(s, 64)
	if e != nil || math.IsNaN(x) || math.IsInf(x, 0) {
		fail("svg: opacity %q is not a number", s)
	}
	return math.Min(1, math.Max(0, x*k))
}

func svgPaintFrom(s string, cur svgColor) svgPaintSpec {
	s = strings.TrimSpace(s)
	if s == "none" {
		return svgPaintSpec{set: true, none: true}
	}
	if strings.HasPrefix(s, "url(") {
		j := strings.IndexByte(s, ')')
		if j < 0 {
			fail("svg: bad paint %q", s)
		}
		ref := strings.Trim(strings.TrimSpace(s[4:j]), `"'`)
		if !strings.HasPrefix(ref, "#") {
			fail("svg: only local paint references (url(#id)) are supported, not %q", s)
		}
		return svgPaintSpec{set: true, ref: ref[1:]}
	}
	if c, ok := svgParseColor(s, cur); ok {
		return svgPaintSpec{set: true, col: c}
	}
	fail("svg: paint %q is not supported (colours, none, currentColor, url(#id))", s)
	return svgPaintSpec{}
}

// svgProps merges the presentation attributes and the style attribute of a node, style winning.
func svgProps(n *svgNode) map[string]string {
	p := map[string]string{}
	for k, v := range n.attr {
		p[k] = v
	}
	if st, ok := n.attr["style"]; ok {
		for _, d := range strings.Split(st, ";") {
			d = strings.TrimSpace(d)
			if d == "" {
				continue
			}
			i := strings.IndexByte(d, ':')
			if i < 0 {
				fail("svg: bad style declaration %q", d)
			}
			p[strings.TrimSpace(d[:i])] = strings.TrimSpace(d[i+1:])
		}
	}
	return p
}

// Properties that change the picture and that this reader does not implement: refused unless set to their default.
var svgRefusedWhenSet = map[string]string{
	"clip-path": "none", "mask": "none", "filter": "none", "marker-start": "none", "marker-mid": "none", "marker-end": "none",
	"marker": "none", "mix-blend-mode": "normal", "paint-order": "normal", "vector-effect": "none", "isolation": "auto",
	"transform-origin": "0 0", "systemLanguage": "", "requiredFeatures": "", "requiredExtensions": "",
}

func svgApplyProps(st svgStyle, p map[string]string) svgStyle {
	for k, v := range p {
		if want, bad := svgRefusedWhenSet[k]; bad && strings.TrimSpace(v) != want {
			fail("svg: the property %s=%q is not supported", k, strings.TrimSpace(v))
		}
	}
	if v, ok := p["shape-rendering"]; ok && strings.TrimSpace(v) == "crispEdges" {
		fail("svg: shape-rendering=crispEdges (no anti-aliasing) is not supported")
	}
	if v, ok := p["color"]; ok {
		c, good := svgParseColor(v, st.color)
		if !good {
			fail("svg: color %q is not supported", v)
		}
		st.color = c
	}
	if v, ok := p["fill"]; ok {
		st.fill = svgPaintFrom(v, st.color)
	}
	if v, ok := p["stroke"]; ok {
		st.stroke = svgPaintFrom(v, st.color)
	}
	if v, ok := p["fill-opacity"]; ok {
		st.fillOpacity = svgOpacity(v)
	}
	if v, ok := p["stroke-opacity"]; ok {
		st.strokeOpacity = svgOpacity(v)
	}
	if v, ok := p["fill-rule"]; ok {
		switch strings.TrimSpace(v) {
		case "nonzero":
			st.fillRule = 0
		case "evenodd":
			st.fillRule = 1
		default:
			fail("svg: fill-rule %q is not supported", v)
		}
	}
	if v, ok := p["stroke-width"]; ok {
		st.width = svgLen(v, 0, "stroke-width")
		if st.width < 0 {
			fail("svg: stroke-width is negative")
		}
	}
	if v, ok := p["stroke-linejoin"]; ok {
		switch strings.TrimSpace(v) {
		case "miter":
			st.join = 0
		case "round":
			st.join = 1
		case "bevel":
			st.join = 2
		default:
			fail("svg: stroke-linejoin %q is not supported (miter, round, bevel)", v)
		}
	}
	if v, ok := p["stroke-linecap"]; ok {
		switch strings.TrimSpace(v) {
		case "butt":
			st.cap = 0
		case "round":
			st.cap = 1
		case "square":
			st.cap = 2
		default:
			fail("svg: stroke-linecap %q is not supported", v)
		}
	}
	if v, ok := p["stroke-miterlimit"]; ok {
		x, e := strconv.ParseFloat(strings.TrimSpace(v), 64)
		if e != nil || x < 1 {
			fail("svg: stroke-miterlimit must be a number of at least 1")
		}
		st.miter = x
	}
	if v, ok := p["stroke-dasharray"]; ok {
		v = strings.TrimSpace(v)
		st.dashes = nil
		if v != "none" {
			for _, f := range strings.FieldsFunc(v, func(r rune) bool { return r == ',' || r == ' ' || r == '\t' || r == '\n' }) {
				d := svgLen(f, 0, "stroke-dasharray")
				if d < 0 {
					fail("svg: stroke-dasharray has a negative length")
				}
				st.dashes = append(st.dashes, d)
			}
			sum := 0.0
			for _, d := range st.dashes {
				sum += d
			}
			if sum == 0 {
				st.dashes = nil // an all-zero pattern means a solid line in SVG
			}
		}
	}
	if v, ok := p["stroke-dashoffset"]; ok {
		st.dashOff = svgLen(v, 0, "stroke-dashoffset")
	}
	if v, ok := p["visibility"]; ok {
		switch strings.TrimSpace(v) {
		case "visible":
			st.visible = true
		case "hidden", "collapse":
			st.visible = false
		default:
			fail("svg: visibility %q is not supported", v)
		}
	}
	return st
}

// ---- gradients ----------------------------------------------------------------------------------------------------

type svgReader struct {
	byID  map[string]*svgNode
	items []Val
	vw, vh float64
	count int
}

func (r *svgReader) index(n *svgNode) {
	if id, ok := n.attr["id"]; ok {
		if _, dup := r.byID[id]; dup {
			fail("svg: the id %q is used twice", id)
		}
		r.byID[id] = n
	}
	for _, c := range n.children {
		r.index(c)
	}
}

// gradAttr looks an attribute up the href chain.
func (r *svgReader) gradAttr(n *svgNode, key string) (string, bool) {
	seen := 0
	for cur := n; cur != nil && seen < 16; seen++ {
		if v, ok := cur.attr[key]; ok {
			return v, true
		}
		h, ok := cur.attr["href"]
		if !ok || !strings.HasPrefix(h, "#") {
			return "", false
		}
		cur = r.byID[h[1:]]
		if cur == nil || (cur.name != "linearGradient" && cur.name != "radialGradient") {
			return "", false
		}
	}
	return "", false
}

func (r *svgReader) gradStops(n *svgNode) []svgNode {
	seen := 0
	for cur := n; cur != nil && seen < 16; seen++ {
		var st []svgNode
		for _, c := range cur.children {
			if c.name == "stop" {
				st = append(st, *c)
			} else if !strings.HasPrefix(c.name, "{foreign}") && c.name != "title" && c.name != "desc" && c.name != "metadata" {
				fail("svg: <%s> inside a gradient is not supported", c.name)
			}
		}
		if len(st) > 0 {
			return st
		}
		h, ok := cur.attr["href"]
		if !ok || !strings.HasPrefix(h, "#") {
			return nil
		}
		cur = r.byID[h[1:]]
	}
	return nil
}

func svgFrac(s string, def float64, what string) float64 {
	if strings.TrimSpace(s) == "" {
		return def
	}
	return svgLen(s, 1, what)
}

// paintFor turns a paint spec into a paint array in the element's user space; ok is false for "no paint".
func (r *svgReader) paintFor(sp svgPaintSpec, bbox vbox, hasBox bool, opacityScale float64) ([]float64, bool) {
	if sp.none {
		return nil, false
	}
	if sp.ref == "" {
		if sp.col.a <= 0 {
			return nil, false
		}
		return []float64{0, sp.col.rgb[0], sp.col.rgb[1], sp.col.rgb[2], sp.col.a}, true
	}
	g := r.byID[sp.ref]
	if g == nil {
		fail("svg: the paint server #%s does not exist", sp.ref)
	}
	if g.name != "linearGradient" && g.name != "radialGradient" {
		fail("svg: #%s is a <%s>, only gradients can be used as paint", sp.ref, g.name)
	}
	stops := r.gradStops(g)
	if len(stops) == 0 {
		return nil, false
	}
	units, _ := r.gradAttr(g, "gradientUnits")
	obb := units != "userSpaceOnUse"
	if units != "" && units != "userSpaceOnUse" && units != "objectBoundingBox" {
		fail("svg: gradientUnits=%q is not valid", units)
	}
	var m vmat = vIdentity
	if obb {
		if !hasBox || bbox.x1-bbox.x0 <= 0 || bbox.y1-bbox.y0 <= 0 {
			return nil, false // a gradient on a shape with no width or height is not painted
		}
		m = vmat{bbox.x1 - bbox.x0, 0, 0, bbox.y1 - bbox.y0, bbox.x0, bbox.y0}
	}
	if gt, ok := r.gradAttr(g, "gradientTransform"); ok {
		m = m.mul(svgTransform(gt))
	}
	spread := 0.0
	if sm, ok := r.gradAttr(g, "spreadMethod"); ok {
		switch strings.TrimSpace(sm) {
		case "pad":
		case "reflect":
			spread = 1
		case "repeat":
			spread = 2
		default:
			fail("svg: spreadMethod=%q is not valid", sm)
		}
	}
	// lengths: fractions for objectBoundingBox, user units (percent of the viewport) otherwise
	get := func(key string, def float64, ref float64) float64 {
		v, ok := r.gradAttr(g, key)
		if !ok {
			return def
		}
		v = strings.TrimSpace(v)
		if obb {
			if strings.HasSuffix(v, "%") {
				return svgLen(v, 1, key)
			}
			return svgLen(v, 0, key)
		}
		return svgLen(v, ref, key)
	}
	vw, vh := r.vw, r.vh
	vd := math.Sqrt((vw*vw + vh*vh) / 2)
	one := 1.0
	half := 0.5
	if !obb {
		one, half = 1, 0.5 // defaults are percentages: resolved below
	}
	var pa []float64
	pa = append(pa, 0)
	if g.name == "linearGradient" {
		pa[0] = 1
	} else {
		pa[0] = 2
	}
	pa = append(pa, m[:]...)
	pa = append(pa, spread)
	if g.name == "linearGradient" {
		dx2, dx1, dy := one, 0.0, 0.0
		if !obb {
			dx2 = vw
		}
		x1, y1, x2, y2 := get("x1", dx1, vw), get("y1", dy, vh), get("x2", dx2, vw), get("y2", dy, vh)
		pa = append(pa, x1, y1, x2, y2)
	} else {
		dc, dr := half, half
		cxv, cyv, rv := dc, dc, dr
		if !obb {
			cxv, cyv, rv = vw/2, vh/2, vd/2
		}
		cx, cy, rr := get("cx", cxv, vw), get("cy", cyv, vh), get("r", rv, vd)
		fx, fy := get("fx", cx, vw), get("fy", cy, vh)
		if fr, ok := r.gradAttr(g, "fr"); ok {
			if v := svgLen(fr, 1, "fr"); v != 0 {
				fail("svg: a radial gradient with a focal radius (fr) is not supported")
			}
		}
		if rr > 0 {
			// SVG 1.1: a focus outside the circle is moved onto it; keep it just inside
			dx, dy := fx-cx, fy-cy
			if d := math.Hypot(dx, dy); d >= rr {
				k := rr * 0.999 / d
				fx, fy = cx+dx*k, cy+dy*k
			}
		}
		pa = append(pa, cx, cy, rr, fx, fy)
	}
	pa = append(pa, float64(len(stops)))
	prev := 0.0
	for _, s := range stops {
		props := svgProps(&s)
		off := 0.0
		if v, ok := props["offset"]; ok {
			off = svgLen(strings.TrimSpace(v), 1, "stop offset")
		}
		off = math.Min(1, math.Max(0, off))
		if off < prev {
			off = prev
		}
		prev = off
		c := svgColor{[3]float64{0, 0, 0}, 1}
		if v, ok := props["stop-color"]; ok {
			cc, good := svgParseColor(v, svgColor{[3]float64{0, 0, 0}, 1})
			if !good {
				fail("svg: stop-color %q is not supported", v)
			}
			c = cc
		}
		if v, ok := props["stop-opacity"]; ok {
			c.a *= svgOpacity(v)
		}
		pa = append(pa, off, c.rgb[0], c.rgb[1], c.rgb[2], c.a)
	}
	// a gradient whose own geometry is degenerate is kept: the kernel paints its last stop
	return pa, true
}

// ---- elements -----------------------------------------------------------------------------------------------------

func (r *svgReader) shapePath(n *svgNode, props map[string]string) []float64 {
	num := func(key string, def float64, ref float64) float64 {
		v, ok := props[key]
		if !ok {
			return def
		}
		return svgLen(v, ref, key)
	}
	vw, vh := r.vw, r.vh
	vd := math.Sqrt((vw*vw + vh*vh) / 2)
	switch n.name {
	case "path":
		d, ok := n.attr["d"]
		if !ok {
			return nil
		}
		return vecParsePath(d)
	case "rect":
		x, y := num("x", 0, vw), num("y", 0, vh)
		w, h := num("width", 0, vw), num("height", 0, vh)
		if w < 0 || h < 0 {
			fail("svg: <rect> has a negative size")
		}
		if w == 0 || h == 0 {
			return nil
		}
		rx, ry := -1.0, -1.0
		if _, ok := props["rx"]; ok {
			rx = num("rx", 0, vw)
		}
		if _, ok := props["ry"]; ok {
			ry = num("ry", 0, vh)
		}
		if rx < 0 && ry < 0 {
			rx, ry = 0, 0
		} else if rx < 0 {
			rx = ry
		} else if ry < 0 {
			ry = rx
		}
		rx, ry = math.Min(rx, w/2), math.Min(ry, h/2)
		if rx <= 0 || ry <= 0 {
			return []float64{0, x, y, 1, x + w, y, 1, x + w, y + h, 1, x, y + h, 5}
		}
		return []float64{
			0, x + rx, y, 1, x + w - rx, y, 4, rx, ry, 0, 0, 1, x + w, y + ry, 1, x + w, y + h - ry,
			4, rx, ry, 0, 0, 1, x + w - rx, y + h, 1, x + rx, y + h, 4, rx, ry, 0, 0, 1, x, y + h - ry,
			1, x, y + ry, 4, rx, ry, 0, 0, 1, x + rx, y, 5,
		}
	case "circle", "ellipse":
		cx, cy := num("cx", 0, vw), num("cy", 0, vh)
		var rx, ry float64
		if n.name == "circle" {
			rx = num("r", 0, vd)
			ry = rx
		} else {
			rx, ry = num("rx", 0, vw), num("ry", 0, vh)
		}
		if rx < 0 || ry < 0 {
			fail("svg: <%s> has a negative radius", n.name)
		}
		if rx == 0 || ry == 0 {
			return nil
		}
		return []float64{
			0, cx + rx, cy, 4, rx, ry, 0, 0, 1, cx, cy + ry, 4, rx, ry, 0, 0, 1, cx - rx, cy,
			4, rx, ry, 0, 0, 1, cx, cy - ry, 4, rx, ry, 0, 0, 1, cx + rx, cy, 5,
		}
	case "line":
		return []float64{0, num("x1", 0, vw), num("y1", 0, vh), 1, num("x2", 0, vw), num("y2", 0, vh)}
	case "polyline", "polygon":
		pts := svgNums(n.attr["points"], "points")
		if len(pts)%2 != 0 {
			fail("svg: <%s> has an odd number of coordinates", n.name)
		}
		if len(pts) < 4 {
			return nil
		}
		var p []float64
		for i := 0; i < len(pts); i += 2 {
			op := 1.0
			if i == 0 {
				op = 0
			}
			p = append(p, op, pts[i], pts[i+1])
		}
		if n.name == "polygon" {
			p = append(p, 5)
		}
		return p
	}
	return nil
}

func listOf(vs ...Val) Val {
	l := listval()
	*l.list() = append(*l.list(), vs...)
	return l
}

func arrVal(x []float64) Val {
	if x == nil {
		x = []float64{}
	}
	return Val{A: x, K: 1}
}

func (r *svgReader) walk(n *svgNode, st svgStyle, ctm vmat, depth int) {
	for _, c := range n.children {
		name := c.name
		switch name {
		case "title", "desc", "metadata", "defs", "linearGradient", "radialGradient", "stop":
			continue
		}
		if strings.HasPrefix(name, "{foreign}") {
			continue // elements of other namespaces (editor metadata) never render
		}
		props := svgProps(c)
		if props["display"] == "none" {
			continue
		}
		switch name {
		case "g", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon":
		default:
			fail("svg: the element <%s> is not supported (supported: svg g path rect circle ellipse line polyline polygon linearGradient radialGradient)", name)
		}
		r.count++
		cst := svgApplyProps(st, props)
		cctm := ctm
		if t, ok := props["transform"]; ok {
			cctm = ctm.mul(svgTransform(t))
		}
		op := 1.0
		if v, ok := props["opacity"]; ok {
			op = svgOpacity(v)
		}
		if op < 1 {
			r.items = append(r.items, listOf(number(0), number(op)))
		}
		if name == "g" {
			if depth > svgMaxDepth {
				fail("svg: nesting too deep")
			}
			r.walk(c, cst, cctm, depth+1)
		} else {
			r.shape(c, props, cst, cctm)
		}
		if op < 1 {
			r.items = append(r.items, listOf(number(1)))
		}
	}
}

func (r *svgReader) shape(n *svgNode, props map[string]string, st svgStyle, ctm vmat) {
	if !st.visible {
		return
	}
	p := r.shapePath(n, props)
	if len(p) == 0 {
		return
	}
	vecCheck(p)
	if math.Abs(ctm.det()) < 1e-300 {
		return // a singular transform collapses the element: nothing to draw
	}
	box, has := vecBounds(p)
	var fill, stroke []float64
	var hasFill, hasStroke bool
	fillSpec, strokeSpec := st.fill, st.stroke
	fill, hasFill = r.paintFor(fillSpec, box, has, 1)
	stroke, hasStroke = r.paintFor(strokeSpec, box, has, 1)
	if hasStroke && st.width == 0 {
		hasStroke = false
	}
	if !hasFill && !hasStroke {
		return
	}
	if !hasFill {
		fill = []float64{}
	}
	if !hasStroke {
		stroke = []float64{}
	}
	dashes := st.dashes
	if dashes == nil {
		dashes = []float64{}
	}
	r.items = append(r.items, listOf(number(2), arrVal(p), arrVal(ctm[:]), number(float64(st.fillRule)), arrVal(fill),
		number(st.fillOpacity), arrVal(stroke), number(st.strokeOpacity), number(st.width), number(float64(st.join)),
		number(float64(st.cap)), number(st.miter), arrVal(dashes), number(st.dashOff)))
}

func vecSVGRead(src string) Val {
	root := svgParseTree(src)
	r := &svgReader{byID: map[string]*svgNode{}}
	r.index(root)
	rp := svgProps(root)
	// viewBox and size
	var vb []float64
	if v, ok := root.attr["viewBox"]; ok {
		vb = svgNums(v, "viewBox")
		if len(vb) != 4 || vb[2] <= 0 || vb[3] <= 0 {
			fail("svg: viewBox needs four numbers with positive width and height")
		}
	}
	sizeOf := func(key string, ref float64) float64 {
		v, ok := root.attr[key]
		if !ok || strings.HasSuffix(strings.TrimSpace(v), "%") {
			return 0
		}
		x := svgLen(v, 0, key)
		if x <= 0 {
			fail("svg: %s must be positive", key)
		}
		return x
	}
	w, h := sizeOf("width", 0), sizeOf("height", 0)
	switch {
	case w == 0 && h == 0 && vb == nil:
		fail("svg: the file has no width, height or viewBox, so it has no size")
	case w == 0 && h == 0:
		w, h = vb[2], vb[3]
	case w == 0:
		if vb != nil {
			w = h * vb[2] / vb[3]
		} else {
			fail("svg: width is missing")
		}
	case h == 0:
		if vb != nil {
			h = w * vb[3] / vb[2]
		} else {
			fail("svg: height is missing")
		}
	}
	if w > 1e6 || h > 1e6 {
		fail("svg: size above 1000000")
	}
	r.vw, r.vh = w, h
	ctm := vIdentity
	if vb != nil {
		r.vw, r.vh = vb[2], vb[3]
		par := strings.Fields(root.attr["preserveAspectRatio"])
		align, slice := "xMidYMid", false
		if len(par) > 0 {
			align = par[0]
		}
		if len(par) > 1 {
			switch par[1] {
			case "meet":
			case "slice":
				slice = true
			default:
				fail("svg: preserveAspectRatio %q is not valid", root.attr["preserveAspectRatio"])
			}
		}
		sx, sy := w/vb[2], h/vb[3]
		var tx, ty float64
		if align == "none" {
			tx, ty = 0, 0
		} else {
			s := math.Min(sx, sy)
			if slice {
				s = math.Max(sx, sy)
			}
			sx, sy = s, s
			ex, ey := w-vb[2]*s, h-vb[3]*s
			fx, fy := 0.5, 0.5
			if len(align) != 8 || align[0] != 'x' || align[4] != 'Y' {
				fail("svg: preserveAspectRatio %q is not valid", align)
			}
			switch align[1:4] {
			case "Min":
				fx = 0
			case "Mid":
			case "Max":
				fx = 1
			default:
				fail("svg: preserveAspectRatio %q is not valid", align)
			}
			switch align[5:8] {
			case "Min":
				fy = 0
			case "Mid":
			case "Max":
				fy = 1
			default:
				fail("svg: preserveAspectRatio %q is not valid", align)
			}
			tx, ty = ex*fx, ey*fy
		}
		ctm = vmat{sx, 0, 0, sy, tx - vb[0]*sx, ty - vb[1]*sy}
	}
	st := svgApplyProps(svgDefaultStyle(), rp)
	if t, ok := root.attr["transform"]; ok {
		ctm = ctm.mul(svgTransform(t))
	}
	if props := rp; props["display"] == "none" {
		return listOf(number(w), number(h), listval())
	}
	// the root's own opacity
	op := 1.0
	if v, ok := rp["opacity"]; ok {
		op = svgOpacity(v)
	}
	if op < 1 {
		r.items = append(r.items, listOf(number(0), number(op)))
	}
	r.walk(root, st, ctm, 0)
	if op < 1 {
		r.items = append(r.items, listOf(number(1)))
	}
	items := listval()
	*items.list() = append(*items.list(), r.items...)
	return listOf(number(w), number(h), items)
}

// ---- writer -------------------------------------------------------------------------------------------------------

func svgColorAttr(r, g, b float64) string {
	q := func(x float64) int { return int(math.Min(255, math.Max(0, math.Round(x)))) }
	return fmt.Sprintf("#%02x%02x%02x", q(r), q(g), q(b))
}

func vecSVGWrite(scene Val) Val {
	l := *scene.list()
	if len(l) != 3 {
		fail("svg: a scene is [width, height, items]")
	}
	w, h := l[0].num(), l[1].num()
	if !(w > 0 && h > 0 && w <= 1e6 && h <= 1e6) {
		fail("svg: the scene size must be between 0 and 1000000")
	}
	items := *l[2].list()
	var defs, body bytes.Buffer
	gid := 0
	depth := 0
	paintAttr := func(p []float64, name string, op float64) string {
		if len(p) == 0 {
			return fmt.Sprintf(` %s="none"`, name)
		}
		var s string
		if int(p[0]) == 0 {
			if len(p) != 5 {
				fail("svg: a solid paint has five numbers")
			}
			s = fmt.Sprintf(` %s="%s"`, name, svgColorAttr(p[1], p[2], p[3]))
			if p[4] < 1 {
				s += fmt.Sprintf(` %s-opacity="%s"`, name, fmtNum(p[4]*op))
			} else if op < 1 {
				s += fmt.Sprintf(` %s-opacity="%s"`, name, fmtNum(op))
			}
			return s
		}
		pp := vecPaint(arrVal(p)) // validates
		_ = pp
		id := fmt.Sprintf("g%d", gid)
		gid++
		kind := int(p[0])
		var n int
		fmt.Fprintf(&defs, `<%sGradient id="%s" gradientUnits="userSpaceOnUse"`, map[int]string{1: "linear", 2: "radial"}[kind], id)
		if kind == 1 {
			fmt.Fprintf(&defs, ` x1="%s" y1="%s" x2="%s" y2="%s"`, fmtNum(p[8]), fmtNum(p[9]), fmtNum(p[10]), fmtNum(p[11]))
			n = 12
		} else {
			fmt.Fprintf(&defs, ` cx="%s" cy="%s" r="%s" fx="%s" fy="%s"`, fmtNum(p[8]), fmtNum(p[9]), fmtNum(p[10]), fmtNum(p[11]), fmtNum(p[12]))
			n = 13
		}
		sp := []string{"pad", "reflect", "repeat"}[int(p[7])]
		fmt.Fprintf(&defs, ` spreadMethod="%s" gradientTransform="matrix(%s %s %s %s %s %s)">`, sp,
			fmtNum(p[1]), fmtNum(p[2]), fmtNum(p[3]), fmtNum(p[4]), fmtNum(p[5]), fmtNum(p[6]))
		cnt := int(p[n])
		for s := 0; s < cnt; s++ {
			b := n + 1 + s*5
			fmt.Fprintf(&defs, `<stop offset="%s" stop-color="%s" stop-opacity="%s"/>`, fmtNum(p[b]), svgColorAttr(p[b+1], p[b+2], p[b+3]), fmtNum(p[b+4]))
		}
		fmt.Fprintf(&defs, "</%sGradient>\n", map[int]string{1: "linear", 2: "radial"}[kind])
		s = fmt.Sprintf(` %s="url(#%s)"`, name, id)
		if op < 1 {
			s += fmt.Sprintf(` %s-opacity="%s"`, name, fmtNum(op))
		}
		return s
	}
	for _, it := range items {
		f := *it.list()
		if len(f) == 0 {
			fail("svg: an empty item")
		}
		switch int(f[0].num()) {
		case 0:
			if len(f) != 2 {
				fail("svg: a group item is [0 opacity]")
			}
			op := vecArgNum(f[1], "group opacity", 0, 1)
			fmt.Fprintf(&body, `<g opacity="%s">`+"\n", fmtNum(op))
			depth++
		case 1:
			if depth == 0 {
				fail("svg: a group ends that never began")
			}
			body.WriteString("</g>\n")
			depth--
		case 2:
			if len(f) != 14 {
				fail("svg: a shape item has 14 fields")
			}
			path := f[1].arr()
			vecCheck(path)
			ctm := vecMatrix(f[2])
			rule := f[3].int()
			fill, stroke := f[4].arr(), f[6].arr()
			var s strings.Builder
			fmt.Fprintf(&s, `<path d="%s"`, vecFormatPath(path))
			if ctm != vIdentity {
				fmt.Fprintf(&s, ` transform="matrix(%s %s %s %s %s %s)"`, fmtNum(ctm[0]), fmtNum(ctm[1]), fmtNum(ctm[2]), fmtNum(ctm[3]), fmtNum(ctm[4]), fmtNum(ctm[5]))
			}
			s.WriteString(paintAttr(fill, "fill", vecArgNum(f[5], "fill opacity", 0, 1)))
			if rule == 1 {
				s.WriteString(` fill-rule="evenodd"`)
			}
			if len(stroke) > 0 {
				s.WriteString(paintAttr(stroke, "stroke", vecArgNum(f[7], "stroke opacity", 0, 1)))
				fmt.Fprintf(&s, ` stroke-width="%s"`, fmtNum(vecArgNum(f[8], "stroke width", 0, 1e7)))
				fmt.Fprintf(&s, ` stroke-linejoin="%s"`, []string{"miter", "round", "bevel"}[f[9].int()%3])
				fmt.Fprintf(&s, ` stroke-linecap="%s"`, []string{"butt", "round", "square"}[f[10].int()%3])
				fmt.Fprintf(&s, ` stroke-miterlimit="%s"`, fmtNum(vecArgNum(f[11], "miter limit", 1, 1e6)))
				da := f[12].arr()
				if len(da) > 0 {
					var parts []string
					for _, x := range da {
						parts = append(parts, fmtNum(x))
					}
					fmt.Fprintf(&s, ` stroke-dasharray="%s" stroke-dashoffset="%s"`, strings.Join(parts, " "), fmtNum(f[13].num()))
				}
			}
			s.WriteString("/>\n")
			body.WriteString(s.String())
		default:
			fail("svg: unknown item kind %d", int(f[0].num()))
		}
	}
	if depth != 0 {
		fail("svg: a group was never closed")
	}
	var out strings.Builder
	fmt.Fprintf(&out, `<svg xmlns="http://www.w3.org/2000/svg" width="%s" height="%s" viewBox="0 0 %s %s">`+"\n", fmtNum(w), fmtNum(h), fmtNum(w), fmtNum(h))
	if defs.Len() > 0 {
		out.WriteString("<defs>\n")
		out.Write(defs.Bytes())
		out.WriteString("</defs>\n")
	}
	out.Write(body.Bytes())
	out.WriteString("</svg>\n")
	return stringval(out.String())
}

