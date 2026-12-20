package main

import (
	"bufio"
	"bytes"
	_ "embed"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
)

const version = "0.0.18"

//go:embed core.json
var coreJSON []byte

type Token struct {
	S    string
	Line int
	Kind byte
}

func fail(f string, a ...any) { panic(fmt.Sprintf(f, a...)) }
func lex(s string) []Token {
	var out []Token
	line := 1
	r := []rune(s)
	for i := 0; i < len(r); {
		c := r[i]
		if c == '\n' {
			line++
			i++
			continue
		}
		if unicode.IsSpace(c) {
			i++
			continue
		}
		if c == '#' {
			for i < len(r) && r[i] != '\n' {
				i++
			}
			continue
		}
		start := i
		k := byte('s')
		if unicode.IsLetter(c) || c == '_' {
			k = 'i'
			i++
			for i < len(r) && (unicode.IsLetter(r[i]) || unicode.IsDigit(r[i]) || r[i] == '_') {
				i++
			}
		} else if unicode.IsDigit(c) || (c == '.' && i+1 < len(r) && unicode.IsDigit(r[i+1])) {
			k = 'n'
			i++
			for i < len(r) && (unicode.IsDigit(r[i]) || r[i] == '.') {
				i++
			}
			if i < len(r) && (r[i] == 'e' || r[i] == 'E') {
				i++
				if i < len(r) && (r[i] == '+' || r[i] == '-') {
					i++
				}
				for i < len(r) && unicode.IsDigit(r[i]) {
					i++
				}
			}
		} else if c == '"' {
			k = 'q'
			i++
			for i < len(r) && r[i] != '"' {
				if r[i] == '\\' {
					i++
				}
				i++
			}
			if i >= len(r) {
				fail("line %d: unterminated string", line)
			}
			i++
		} else {
			i++
			if i < len(r) && strings.Contains(" == != <= >= && || ", " "+string(r[start:i+1])+" ") {
				i++
			}
		}
		out = append(out, Token{string(r[start:i]), line, k})
	}
	return append(out, Token{"<EOF>", line, 'e'})
}

// Bytecode opcodes; all control flow and operands are compiled before execution.
const (
	Num = iota
	Str
	Get
	Set
	Add
	Sub
	Mul
	Div
	Mod
	Neg
	Not
	Eq
	Ne
	Lt
	Le
	Gt
	Ge
	Jmp
	Jz
	Call
	Ret
	Pop
	Index
	Store
	Dup
	Jnz
)

type Instr struct {
	Op int
	A  int
	N  float64
	S  string
}
type Fn struct {
	Name   string
	Params int
	Slots  int
	Code   []Instr
}
type Program struct {
	Magic     string
	Functions map[string]*Fn
}
type Parser struct {
	t    []Token
	i    int
	p    *Program
	f    *Fn
	vars map[string]int
}

func (p *Parser) cur() Token       { return p.t[p.i] }
func (p *Parser) is(s string) bool { return p.cur().S == s }
func (p *Parser) take() Token {
	t := p.cur()
	if t.Kind == 'e' {
		fail("line %d: unexpected end", t.Line)
	}
	p.i++
	return t
}
func (p *Parser) accept(s string) bool {
	if p.is(s) {
		p.take()
		return true
	}
	return false
}
func (p *Parser) want(s string) {
	if !p.accept(s) {
		fail("line %d: expected %s, got %s", p.cur().Line, s, p.cur().S)
	}
}
func (p *Parser) name() string {
	t := p.take()
	if t.Kind != 'i' {
		fail("line %d: expected identifier", t.Line)
	}
	return t.S
}
func (p *Parser) emit(op, a int, n float64, s string) int {
	p.f.Code = append(p.f.Code, Instr{op, a, n, s})
	return len(p.f.Code) - 1
}
func (p *Parser) op(op int)   { p.emit(op, 0, 0, "") }
func (p *Parser) patch(i int) { p.f.Code[i].A = len(p.f.Code) }
func (p *Parser) slot(s string, declare bool) int {
	v, ok := p.vars[s]
	if declare {
		if ok {
			fail("duplicate variable %s in %s", s, p.f.Name)
		}
		v = p.f.Slots
		p.vars[s] = v
		p.f.Slots++
	} else if !ok {
		fail("line %d: unknown variable %s", p.cur().Line, s)
	}
	return v
}

var prec = map[string]int{"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, "<=": 4, ">": 4, ">=": 4, "+": 5, "-": 5, "*": 6, "/": 6, "%": 6}
var ops = map[string]int{"+": Add, "-": Sub, "*": Mul, "/": Div, "%": Mod, "==": Eq, "!=": Ne, "<": Lt, "<=": Le, ">": Gt, ">=": Ge}

func (p *Parser) expr(min int) {
	t := p.take()
	switch {
	case t.S == "-":
		p.expr(7)
		p.op(Neg)
	case t.S == "!":
		p.expr(7)
		p.op(Not)
	case t.S == "(":
		p.expr(1)
		p.want(")")
	case t.Kind == 'n':
		v, e := strconv.ParseFloat(t.S, 64)
		if e != nil || math.IsInf(v, 0) {
			fail("invalid number %s", t.S)
		}
		p.emit(Num, 0, v, "")
	case t.Kind == 'q':
		s, e := strconv.Unquote(t.S)
		if e != nil {
			fail("invalid string")
		}
		p.emit(Str, 0, 0, s)
	case t.Kind == 'i':
		if p.accept("(") {
			argc := 0
			if !p.is(")") {
				for {
					p.expr(1)
					argc++
					if !p.accept(",") {
						break
					}
				}
			}
			p.want(")")
			p.emit(Call, argc, 0, t.S)
		} else {
			p.emit(Get, p.slot(t.S, false), 0, "")
		}
	default:
		fail("line %d: expected expression, got %s", t.Line, t.S)
	}
	for p.accept("[") {
		p.expr(1)
		p.want("]")
		p.op(Index)
	}
	for {
		op := p.cur().S
		pr := prec[op]
		if pr < min {
			break
		}
		p.take()
		if op == "&&" || op == "||" {
			p.op(Not)
			p.op(Not)
			p.op(Dup)
			jop := Jz
			if op == "||" {
				jop = Jnz
			}
			j := p.emit(jop, 0, 0, "")
			p.op(Pop)
			p.expr(pr + 1)
			p.op(Not)
			p.op(Not)
			p.patch(j)
		} else {
			p.expr(pr + 1)
			p.op(ops[op])
		}
	}
}
func (p *Parser) block() {
	outer := p.vars
	p.vars = make(map[string]int, len(outer))
	for k, v := range outer {
		p.vars[k] = v
	}
	defer func() { p.vars = outer }()
	p.want("{")
	for !p.is("}") {
		p.stmt()
	}
	p.want("}")
}
func (p *Parser) stmt() {
	switch p.cur().S {
	case "let":
		p.take()
		s := p.name()
		p.want("=")
		p.expr(1)
		p.emit(Set, p.slot(s, true), 0, "")
		p.want(";")
	case "while":
		p.take()
		start := len(p.f.Code)
		p.expr(1)
		j := p.emit(Jz, 0, 0, "")
		p.block()
		p.emit(Jmp, start, 0, "")
		p.patch(j)
	case "if":
		p.take()
		p.expr(1)
		j := p.emit(Jz, 0, 0, "")
		p.block()
		if p.accept("else") {
			end := p.emit(Jmp, 0, 0, "")
			p.patch(j)
			p.block()
			p.patch(end)
		} else {
			p.patch(j)
		}
	case "return":
		p.take()
		p.expr(1)
		p.want(";")
		p.op(Ret)
	default:
		if p.cur().Kind == 'i' && p.t[p.i+1].S == "=" {
			s := p.name()
			p.want("=")
			p.expr(1)
			p.emit(Set, p.slot(s, false), 0, "")
			p.want(";")
			return
		}
		if p.cur().Kind == 'i' && p.t[p.i+1].S == "[" { // indexed assignment or expression
			j := p.i + 2
			depth := 1
			for j < len(p.t) && depth > 0 {
				if p.t[j].S == "[" {
					depth++
				}
				if p.t[j].S == "]" {
					depth--
				}
				j++
			}
			if j < len(p.t) && p.t[j].S == "=" {
				s := p.name()
				p.emit(Get, p.slot(s, false), 0, "")
				p.want("[")
				p.expr(1)
				p.want("]")
				p.want("=")
				p.expr(1)
				p.op(Store)
				p.want(";")
				return
			}
		}
		p.expr(1)
		p.want(";")
		p.op(Pop)
	}
}
func compileFile(path string, prog *Program, seen map[string]bool) {
	abs, e := filepath.Abs(path)
	if e != nil {
		fail("%v", e)
	}
	if seen[abs] {
		return
	}
	seen[abs] = true
	b, e := os.ReadFile(abs)
	if e != nil {
		fail("%v", e)
	}
	p := Parser{t: lex(string(b)), p: prog}
	for !p.is("<EOF>") {
		if p.accept("use") {
			t := p.take()
			if t.Kind != 'q' {
				fail("use requires a quoted relative path")
			}
			s, e := strconv.Unquote(t.S)
			if e != nil || filepath.IsAbs(s) {
				fail("invalid import")
			}
			p.want(";")
			compileFile(filepath.Join(filepath.Dir(abs), s), prog, seen)
			continue
		}
		p.want("fn")
		name := p.name()
		if prog.Functions[name] != nil {
			fail("duplicate function %s", name)
		}
		p.f = &Fn{Name: name}
		p.vars = map[string]int{}
		p.want("(")
		if !p.is(")") {
			for {
				p.slot(p.name(), true)
				p.f.Params++
				if !p.accept(",") {
					break
				}
			}
		}
		p.want(")")
		p.block()
		p.emit(Num, 0, 0, "")
		p.op(Ret)
		prog.Functions[name] = p.f
	}
}

var arities = studioMerge(map[string]int{"array": 1, "len": 1, "sqrt": 1, "sin": 1, "cos": 1, "exp": 1, "log": 1, "abs": 1, "floor": 1, "min": 2, "max": 2, "print": 1, "ppm": 4, "png": 4, "assert": 1, "seconds": 0, "arg": 1, "list": 0, "push": 2, "pop": 1, "put": 3, "slice": 3, "concat": 2, "text": 1, "parse_number": 1, "unquote": 1, "read": 1, "file_size": 1, "read_range": 3, "tensor_gemm": 5, "tensor_conv3": 7, "tensor_down2": 7, "tensor_crows": 9, "tensor_gsilu": 8, "tensor_csel": 8, "tensor_diff": 3, "tensor_blit": 5, "tensor_valid": 1, "tensor_mha": 8, "tensor_tile": 8, "tensor_widen": 4, "tensor_ohwi": 4, "resolve": 2, "absolute": 1, "is_absolute": 1, "error": 1, "arity": 1, "primitive": 2, "wav": 3, "write_text": 2, "is_number": 1, "i64": 1, "f64": 1, "is_i64": 1})

func check(p *Program) {
	if p.Magic != "NEXBC1" || p.Functions["main"] == nil || p.Functions["main"].Params != 0 {
		fail("invalid program: fn main() required")
	}
	for name, f := range p.Functions {
		if f == nil || f.Name != name {
			fail("invalid function metadata: %s", name)
		}
		if _, reserved := arities[name]; reserved {
			fail("reserved function: %s", name)
		}
		if f.Params < 0 || f.Slots < f.Params || f.Slots > 100000 {
			fail("bad slots")
		}
		for _, i := range f.Code {
			if i.Op < Num || i.Op > Jnz {
				fail("invalid opcode")
			}
			if (i.Op == Get || i.Op == Set) && (i.A < 0 || i.A >= f.Slots) {
				fail("bad local slot")
			}
			if (i.Op == Jmp || i.Op == Jz || i.Op == Jnz) && (i.A < 0 || i.A >= len(f.Code)) {
				fail("bad jump")
			}
			if i.Op == Call {
				a, ok := arities[i.S]
				if !ok {
					g := p.Functions[i.S]
					if g == nil {
						fail("unknown function %s", i.S)
					}
					a = g.Params
				}
				if i.A != a {
					fail("%s expects %d arguments, got %d", i.S, a, i.A)
				}
			}
		}
		verifyStack(f)
	}
}
func compile(path string) *Program {
	p := &Program{"NEXBC1", map[string]*Fn{}}
	compileFile(path, p, map[string]bool{})
	check(p)
	return p
}

type Val struct {
	N float64
	I int64
	A []float64
	S string
	K byte
	L *[]Val
}

func listval() Val           { a := []Val{}; return Val{K: 3, L: &a} }
func stringval(s string) Val { return Val{K: 2, S: s} }
func (v Val) list() *[]Val {
	if v.K != 3 {
		fail("expected list")
	}
	return v.L
}
func (v Val) size() int {
	switch v.K {
	case 1:
		return len(v.A)
	case 2:
		return len(v.S)
	case 3:
		return len(*v.L)
	}
	fail("expected sequence")
	return 0
}
func (v Val) at(i int) Val {
	if i < 0 || i >= v.size() {
		fail("index %d out of range", i)
	}
	switch v.K {
	case 1:
		return number(v.A[i])
	case 2:
		return number(float64(v.S[i]))
	case 3:
		return (*v.L)[i]
	}
	return Val{}
}
func (v Val) put(i int, x Val) {
	if i < 0 || i >= v.size() {
		fail("index %d out of range", i)
	}
	if v.K == 1 {
		v.A[i] = x.num()
	} else if v.K == 3 {
		(*v.L)[i] = x
	} else {
		fail("not mutable")
	}
}
func equal(a, b Val) bool {
	if a.K != b.K {
		return false
	}
	switch a.K {
	case 0:
		return a.N == b.N
	case 4:
		return a.I == b.I
	case 2:
		return a.S == b.S
	case 3:
		return a.L == b.L
	}
	fail("array equality undefined")
	return false
}
func number(n float64) Val { return Val{N: n} }
func (v Val) num() float64 {
	if v.K != 0 {
		fail("expected number")
	}
	return v.N
}
func (v Val) arr() []float64 {
	if v.K != 1 {
		fail("expected array")
	}
	return v.A
}
func (v Val) str() string {
	if v.K != 2 {
		fail("expected string")
	}
	return v.S
}
func (v Val) int() int {
	n := v.num()
	if math.IsNaN(n) || math.IsInf(n, 0) || n != math.Trunc(n) || n < -1000000000 || n > 1000000000 {
		fail("expected bounded integer")
	}
	return int(n)
}
func truth(b bool) Val {
	if b {
		return number(1)
	}
	return number(0)
}

type VM struct {
	p     *Program
	args  []string
	start time.Time
	depth int
	// Optional interactive execution budget; ordinary runs remain unlimited.
	budget int64
	limited bool
	labPure bool
	trace *labTrace
	out io.Writer
}

// Range offsets are exact binary64 integers within the shared native cap.
func rangeInteger(v Val, cap float64) int64 {
	n := v.num()
	if !(n >= 0 && n <= cap && n == math.Trunc(n)) {
		fail("range: invalid argument")
	}
	return int64(n)
}

func (v *VM) builtin(s string, a []Val) Val {
	if v.labPure {
		switch s {
		case "i64","f64","is_i64","is_number","array","len","list","push","pop","put","slice","concat","text","parse_number","unquote","sqrt","sin","cos","exp","log","abs","floor","min","max","assert","error":
		default: fail("builtin %s is unavailable during challenge checks",s)
		}
	}
	var n float64
	switch s {
	case "i64":
		return toI64(a[0])
	case "f64":
		return toF64(a[0])
	case "is_i64":
		return truth(a[0].K == 4)
	case "is_number":
		return truth(a[0].K == 0)
	case "array":
		l := a[0].int()
		if l < 0 || l > 16000000 {
			fail("array size out of bounds")
		}
		return Val{A: make([]float64, l), K: 1}
	case "len":
		return number(float64(a[0].size()))
	case "list":
		return listval()
	case "push":
		l := a[0].list()
		*l = append(*l, a[1])
		return number(0)
	case "pop":
		l := a[0].list()
		if len(*l) == 0 {
			fail("stack underflow")
		}
		x := (*l)[len(*l)-1]
		(*l)[len(*l)-1] = Val{}
		*l = (*l)[:len(*l)-1]
		return x
	case "put":
		a[0].put(a[1].int(), a[2])
		return number(0)
	case "slice":
		x := a[0].str()
		i, j := a[1].int(), a[2].int()
		if i < 0 || j < i || j > len(x) {
			fail("bad slice")
		}
		return stringval(x[i:j])
	case "concat":
		return stringval(a[0].str() + a[1].str())
	case "text":
		if a[0].K == 4 {
			return stringval(strconv.FormatInt(a[0].I, 10))
		}
		return stringval(strconv.FormatFloat(a[0].num(), 'g', -1, 64))
	case "parse_number":
		x, e := strconv.ParseFloat(a[0].str(), 64)
		if e != nil || math.IsInf(x, 0) || math.IsNaN(x) {
			fail("invalid number")
		}
		return number(x)
	case "unquote":
		x, e := strconv.Unquote(a[0].str())
		if e != nil {
			fail("invalid string")
		}
		return stringval(x)
	case "write_text":
		if e := os.WriteFile(a[0].str(), []byte(a[1].str()), 0644); e != nil {
			fail("%v", e)
		}
		return number(0)
	case "read":
		x, e := os.ReadFile(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		return stringval(string(x))
	case "tensor_gemm":
		return tensorGemm(a)
	case "tensor_conv3":
		return tensorConv3(a)
	case "tensor_down2":
		return tensorDown2(a)
	case "tensor_crows":
		return tensorConvRows(a)
	case "tensor_gsilu":
		return tensorGroupSiLU(a)
	case "tensor_csel":
		return tensorConvSelected(a)
	case "tensor_diff":
		return tensorDiff(a)
	case "tensor_blit":
		return tensorBlit(a)
	case "tensor_valid":
		return tensorValid(a)
	case "tensor_mha":
		return tensorMHA(a)
	case "tensor_tile":
		return tensorTile(a)
	case "tensor_widen", "tensor_ohwi":
		return tensorWiden(a, s == "tensor_ohwi")
	case "file_size", "read_range":
		path := a[0].str()
		var offset, count int64
		if s == "read_range" {
			offset = rangeInteger(a[1], 274877906944)
			count = rangeInteger(a[2], 8388608)
		}
		if len(path) == 0 || len(path) > 4000 || strings.ContainsRune(path, 0) {
			fail("range: invalid path")
		}
		f, e := os.Open(path)
		if e != nil {
			fail("range: open failed")
		}
		defer f.Close()
		size, e := f.Seek(0, io.SeekEnd)
		if e != nil || size < 0 || size > 274877906944 {
			fail("range: invalid file size")
		}
		if s == "file_size" {
			return number(float64(size))
		}
		if offset > size || count > size-offset {
			fail("range: unexpected EOF")
		}
		at, e := f.Seek(offset, io.SeekStart)
		if e != nil || at != offset {
			fail("range: seek failed")
		}
		buf := make([]byte, int(count))
		if _, e = io.ReadFull(f, buf); e != nil {
			if e == io.EOF || e == io.ErrUnexpectedEOF {
				fail("range: unexpected EOF")
			}
			fail("range: read failed")
		}
		return stringval(string(buf))
	case "resolve":
		x, e := filepath.Abs(filepath.Join(filepath.Dir(a[0].str()), a[1].str()))
		if e != nil {
			fail("%v", e)
		}
		return stringval(x)
	case "absolute":
		x, e := filepath.Abs(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		return stringval(x)
	case "is_absolute":
		return truth(filepath.IsAbs(a[0].str()))
	case "error":
		fail("%s", a[0].str())
	case "arity":
		n, ok := arities[a[0].str()]
		if !ok {
			return number(-1)
		}
		return number(float64(n))
	case "primitive":
		name := a[0].str()
		xs := *a[1].list()
		n, ok := arities[name]
		if !ok || n != len(xs) {
			fail("invalid primitive %s", name)
		}
		return v.builtin(name, xs)
	case "print":
		out := v.out
		if out == nil { out = os.Stdout }
		switch a[0].K {
		case 0:
			fmt.Fprintln(out, a[0].N)
		case 1:
			fmt.Fprintln(out, a[0].A)
		case 2:
			fmt.Fprintln(out, a[0].S)
		case 4:
			fmt.Fprintln(out, a[0].I)
		}
	case "assert":
		if a[0].num() == 0 {
			fail("assertion failed")
		}
	case "ppm", "png":
		w, h := a[1].int(), a[2].int()
		pixels := a[3].arr()
		if w <= 0 || h <= 0 || w > 4000 || h > 4000 || len(pixels) != w*h*3 {
			fail("invalid image dimensions")
		}
		f, e := os.Create(a[0].str())
		if e != nil {
			fail("%v", e)
		}
		defer f.Close()
		data := make([]byte, len(pixels))
		for i, x := range pixels {
			if math.IsNaN(x) {
				x = 0
			}
			data[i] = byte(math.Max(0, math.Min(255, x)))
		}
		if s == "png" {
			img := image.NewRGBA(image.Rect(0, 0, w, h))
			for j := 0; j < w*h; j++ {
				copy(img.Pix[j*4:j*4+3], data[j*3:j*3+3])
				img.Pix[j*4+3] = 255
			}
			if e = png.Encode(f, img); e != nil {
				fail("%v", e)
			}
			return number(0)
		}
		b := bufio.NewWriter(f)
		fmt.Fprintf(b, "P6\n%d %d\n255\n", w, h)
		if _, e = b.Write(data); e != nil {
			fail("%v", e)
		}
		if e = b.Flush(); e != nil {
			fail("%v", e)
		}
	case "wav":
		rate := a[1].int()
		samples := a[2].arr()
		if rate < 8000 || rate > 48000 || len(samples)%2 != 0 {
			fail("invalid stereo audio")
		}
		var b bytes.Buffer
		wr := func(x any) {
			if e := binary.Write(&b, binary.LittleEndian, x); e != nil {
				fail("%v", e)
			}
		}
		b.WriteString("RIFF")
		wr(uint32(36 + 2*len(samples)))
		b.WriteString("WAVEfmt ")
		wr(uint32(16))
		wr(uint16(1))
		wr(uint16(2))
		wr(uint32(rate))
		wr(uint32(rate * 4))
		wr(uint16(4))
		wr(uint16(16))
		b.WriteString("data")
		wr(uint32(2 * len(samples)))
		for _, x := range samples {
			if math.IsNaN(x) {
				fail("nonfinite audio")
			}
			wr(int16(math.Round(math.Max(-1, math.Min(1, x)) * 32767)))
		}
		if e := os.WriteFile(a[0].str(), b.Bytes(), 0644); e != nil {
			fail("%v", e)
		}
	case "seconds":
		return number(time.Since(v.start).Seconds())
	case "arg":
		i := a[0].int()
		if i < 0 || i >= len(v.args) {
			fail("missing argument %d", i)
		}
		x, e := strconv.ParseFloat(v.args[i], 64)
		if e != nil {
			fail("invalid numeric argument")
		}
		return number(x)
	case "min":
		return number(math.Min(a[0].num(), a[1].num()))
	case "max":
		return number(math.Max(a[0].num(), a[1].num()))
	default:
		if _, ok := studioArities[s]; ok {
			return studioBuiltin(s, a)
		}
		if _, ok := vectorArities[s]; ok {
			return studioBuiltin(s, a)
		}
		x := a[0].num()
		switch s {
		case "sqrt":
			n = math.Sqrt(x)
		case "sin":
			n = math.Sin(x)
		case "cos":
			n = math.Cos(x)
		case "exp":
			n = math.Exp(x)
		case "log":
			n = math.Log(x)
		case "abs":
			n = math.Abs(x)
		case "floor":
			n = math.Floor(x)
		default:
			fail("unknown builtin")
		}
	}
	return number(n)
}
func (v *VM) run(name string, args []Val) Val {
	if v.trace != nil { v.trace.call(name, v.depth, args) }
	if _, ok := arities[name]; ok {
		return v.builtin(name, args)
	}
	v.depth++
	if v.depth > 512 {
		fail("call depth limit")
	}
	defer func() { v.depth-- }()
	f := v.p.Functions[name]
	locals := make([]Val, f.Slots)
	copy(locals, args)
	s := make([]Val, 0, 32)
	pop := func() Val {
		if len(s) == 0 {
			fail("stack underflow")
		}
		x := s[len(s)-1]
		s = s[:len(s)-1]
		return x
	}
	for pc := 0; pc < len(f.Code); pc++ {
		if v.limited {
			if v.budget <= 0 { fail("interactive instruction budget exhausted") }
			v.budget--
		}
		i := f.Code[pc]
		if v.trace != nil { v.trace.step(name, pc, i.Op, len(s)) }
		switch i.Op {
		case Num:
			s = append(s, number(i.N))
		case Str:
			s = append(s, Val{S: i.S, K: 2})
		case Get:
			// The NEX reference interpreter dispatches on a local opcode.
			// Get, Num, Eq and a conditional jump have no net stack effect.
			// Leave the instructions intact for interior jump targets, traces
			// and exact metering. Mixed and nonnumeric values use normal Eq.
			if pc+3 < len(f.Code) && f.Code[pc+1].Op == Num && f.Code[pc+2].Op == Eq &&
				!v.limited && v.trace == nil && locals[i.A].K == 0 {
				jump := f.Code[pc+3]
				if jump.Op == Jz || jump.Op == Jnz {
					matched := locals[i.A].N == f.Code[pc+1].N
					if matched == (jump.Op == Jnz) {
						pc = jump.A - 1
					} else {
						pc += 3
					}
					continue
				}
			}
			s = append(s, locals[i.A])
		case Set:
			locals[i.A] = pop()
		case Pop:
			pop()
		case Dup:
			s = append(s, s[len(s)-1])
		case Neg:
			x := pop()
			if x.K == 4 {
				s = append(s, checkedI64(Sub, intVal(0), x))
			} else {
				s = append(s, number(-x.num()))
			}
		case Not:
			s = append(s, truth(pop().num() == 0))
		case Jmp:
			pc = i.A - 1
		case Jz:
			if pop().num() == 0 {
				pc = i.A - 1
			}
		case Jnz:
			if pop().num() != 0 {
				pc = i.A - 1
			}
		case Call:
			if i.A > len(s) {
				fail("call stack underflow")
			}
			r := v.run(i.S, s[len(s)-i.A:])
			s = s[:len(s)-i.A]
			s = append(s, r)
		case Ret:
			return pop()
		case Index:
			j := pop().int()
			a := pop()
			s = append(s, a.at(j))
		case Store:
			x := pop()
			j := pop().int()
			a := pop()
			a.put(j, x)
		default:
			bv, av := pop(), pop()
			if av.K == 4 || bv.K == 4 {
				s = append(s, checkedI64(i.Op, av, bv))
				continue
			}
			if i.Op == Eq || i.Op == Ne {
				r := equal(av, bv)
				if i.Op == Ne {
					r = !r
				}
				s = append(s, truth(r))
				continue
			}
			b, a := bv.num(), av.num()
			var r Val
			switch i.Op {
			case Add:
				r = number(a + b)
			case Sub:
				r = number(a - b)
			case Mul:
				r = number(a * b)
			case Div:
				r = number(a / b)
			case Mod:
				r = number(math.Mod(a, b))
			case Eq:
				r = truth(a == b)
			case Ne:
				r = truth(a != b)
			case Lt:
				r = truth(a < b)
			case Le:
				r = truth(a <= b)
			case Gt:
				r = truth(a > b)
			case Ge:
				r = truth(a >= b)
			default:
				fail("bad opcode")
			}
			s = append(s, r)
		}
	}
	fail("missing return")
	return Val{}
}
func execute(p *Program, args []string) {
	v := VM{p: p, args: args, start: time.Now()}
	v.run("main", nil)
}
func core() *Program {
	var p Program
	if e := json.Unmarshal(coreJSON, &p); e != nil {
		fail("core unavailable: %v", e)
	}
	check(&p)
	return &p
}
func unpack(x Val) *Program {
	p := &Program{"NEXBC1", map[string]*Fn{}}
	for _, fv := range *x.list() {
		a := *fv.list()
		f := &Fn{Name: a[0].str(), Params: a[1].int(), Slots: a[2].int()}
		for _, iv := range *a[3].list() {
			i := *iv.list()
			f.Code = append(f.Code, Instr{i[0].int(), i[1].int(), i[2].num(), i[3].str()})
		}
		if p.Functions[f.Name] != nil {
			fail("duplicate function")
		}
		p.Functions[f.Name] = f
	}
	check(p)
	return p
}
func pack(p *Program) Val {
	x := listval()
	for _, f := range p.Functions {
		fv := listval()
		code := listval()
		for _, i := range f.Code {
			iv := listval()
			*iv.L = []Val{number(float64(i.Op)), number(float64(i.A)), number(i.N), stringval(i.S)}
			*code.L = append(*code.L, iv)
		}
		*fv.L = []Val{stringval(f.Name), number(float64(f.Params)), number(float64(f.Slots)), code}
		*x.L = append(*x.L, fv)
	}
	return x
}
func selfCompileMode(path, entry string) *Program {
	v := VM{p: core(), start: time.Now()}
	return unpack(v.run(entry, []Val{stringval(path)}))
}
func selfCompile(path string) *Program { return selfCompileMode(path, "compile_nex") }
func reference(p *Program, args []string) {
	v := VM{p: core(), args: args, start: time.Now()}
	v.run("execute_nex", []Val{pack(p)})
}
func save(p *Program, path string) {
	b, e := json.Marshal(p)
	if e != nil {
		fail("%v", e)
	}
	if e = os.WriteFile(path, b, 0644); e != nil {
		fail("%v", e)
	}
}
func main() {
	defer func() {
		if e := recover(); e != nil {
			fmt.Fprintln(os.Stderr, "nex:", e)
			os.Exit(1)
		}
	}()
	a := os.Args[1:]
	if len(a) == 0 || (len(a) == 1 && (a[0] == "help" || a[0] == "--help" || a[0] == "-h")) {
		fmt.Println("nex repl | run FILE [args] | interpret FILE [args] | check FILE | build FILE -o FILE.nxb | exec FILE [args] | interpret-bc FILE | movie DIR FPS COUNT OUTPUT.avi | build-raw FILE -o FILE.nxb | explain FILE | doctor | version | home | update | rollback | help | bootstrap FILE -o FILE.nxb | self-build FILE -o FILE.nxb | self-build-ref FILE -o FILE.nxb")
		return
	}
	if a[0] == "run" || a[0] == "build" || a[0] == "check" {
		autoUpdate()
	}
	switch a[0] {
	case "repl":
		if len(a) != 1 { fail("usage: nex repl") }
		if e := runREPL(os.Stdin, os.Stdout); e != nil { fail("%v", e) }
	case "home":
		home, e := os.UserHomeDir()
		if e != nil {
			fail("%v", e)
		}
		fmt.Println(filepath.Join(home, ".local/share/nex", version))
	case "update":
		if e := updateCLI(a[1:]); e != nil {
			fail("%v", e)
		}
	case "rollback":
		if len(a) != 1 {
			fail("usage: nex rollback")
		}
		if e := rollbackCLI(); e != nil {
			fail("%v", e)
		}
	case "movie":
		if len(a) != 5 {
			fail("usage: nex movie FRAME_DIR FPS COUNT OUTPUT.avi")
		}
		fps, e := strconv.Atoi(a[2])
		if e != nil {
			fail("invalid fps")
		}
		count, e := strconv.Atoi(a[3])
		if e != nil {
			fail("invalid frame count")
		}
		makeMovie(a[1], a[4], fps, count)
	case "version", "--version":
		fmt.Println("NEX", version, "bytecode NEXBC1")
	case "doctor":
		fmt.Printf("NEX %s\nOS: %s\nArch: %s\nCPUs: %d\nCompiler: NEX (self-hosted core)\nBackend: native bootstrap VM + NEX reference VM (CPU)\nC compiler: not needed\nMetal: not implemented\n", version, runtime.GOOS, runtime.GOARCH, runtime.NumCPU())
	case "bootstrap", "self-build", "self-build-ref":
		if len(a) != 4 || a[2] != "-o" {
			fail("usage: nex %s FILE -o FILE", a[0])
		}
		var p *Program
		if a[0] == "bootstrap" {
			p = compile(a[1])
		} else {
			if a[0] == "self-build-ref" {
				v := VM{p: core(), start: time.Now()}
				av := listval()
				*av.L = []Val{stringval(a[1])}
				p = unpack(v.run("invoke_nex", []Val{pack(core()), stringval("compile_nex"), av, number(0)}))
			} else {
				p = selfCompile(a[1])
			}
		}
		save(p, a[3])
	case "explain":
		if len(a) != 2 {
			fail("usage: nex explain FILE")
		}
		raw := selfCompileMode(a[1], "compile_nex_raw")
		opt := selfCompile(a[1])
		names := make([]string, 0)
		for name, fn := range opt.Functions {
			if !reflect.DeepEqual(fn, raw.Functions[name]) {
				names = append(names, name)
			}
		}
		sort.Strings(names)
		for _, name := range names {
			fmt.Printf("%s: guarded exact sum-of-squares loop rewrite (original loop retained)\n", name)
		}
		fmt.Printf("%d semantic rewrites; raw mode still folds constants\n", len(names))
	case "run", "check", "build", "build-raw", "exec", "interpret", "interpret-bc":
		if len(a) < 2 {
			fail("missing file")
		}
		if a[0] == "exec" || a[0] == "interpret-bc" {
			b, e := os.ReadFile(a[1])
			if e != nil {
				fail("%v", e)
			}
			var p Program
			if e = json.Unmarshal(b, &p); e != nil {
				fail("%v", e)
			}
			check(&p)
			if a[0] == "interpret-bc" {
				reference(&p, a[2:])
			} else {
				execute(&p, a[2:])
			}
			return
		}
		var p *Program
		if a[0] == "build-raw" {
			p = selfCompileMode(a[1], "compile_nex_raw")
		} else {
			p = selfCompile(a[1])
		}
		switch a[0] {
		case "run":
			execute(p, a[2:])
		case "interpret":
			reference(p, a[2:])
		case "check":
			fmt.Printf("OK: %d functions\n", len(p.Functions))
		case "build", "build-raw":
			if len(a) != 4 || a[2] != "-o" {
				fail("usage: nex build FILE -o FILE.nxb")
			}
			b, e := json.Marshal(p)
			if e != nil {
				fail("%v", e)
			}
			if e = os.WriteFile(a[3], b, 0644); e != nil {
				fail("%v", e)
			}
			fmt.Println(a[3])
		}
	default:
		fail("unknown command %s", a[0])
	}
}
