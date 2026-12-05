package main

import (
	"fmt"
	"io"
	"math"
	"sort"
	"strings"
)

// Dynamic counts refer to VM bytecode dispatches, not hardware instructions,
// CPU time, allocations, or theoretical complexity. Only evaluation is
// measured; compilation and cloning are excluded.
type labFunctionTrace struct {
	calls, instructions, peakStack int64
	pcs map[int]int64
}
type labTrace struct {
	functions map[string]*labFunctionTrace
	opcodes [26]int64
	total, calls, maxDepth int64
}
func newLabTrace() *labTrace {
	return &labTrace{functions:make(map[string]*labFunctionTrace)}
}
func (t *labTrace) fn(name string) *labFunctionTrace {
	f:=t.functions[name]
	if f==nil {f=&labFunctionTrace{pcs:map[int]int64{}};t.functions[name]=f}
	return f
}
func (t *labTrace) call(name string,depth int,_ []Val) {
	t.calls++
	t.fn(name).calls++
	if _,builtin:=arities[name];!builtin && int64(depth+1)>t.maxDepth {t.maxDepth=int64(depth+1)}
}
func (t *labTrace) step(name string,pc,opcode,stack int) {
	f:=t.fn(name)
	t.total++
	f.instructions++
	f.pcs[pc]++
	t.opcodes[opcode]++
	if int64(stack)>f.peakStack {f.peakStack=int64(stack)}
}

func labTraceName(name string) string {
	if name==replEntry {return "<expression>"}
	return name
}
func (t *labTrace) print(out io.Writer) {
	fmt.Fprintf(out,"VM dispatches: %d | calls: %d | peak user-function depth: %d\n",t.total,t.calls,t.maxDepth)
	names:=make([]string,0,len(t.functions))
	for n:=range t.functions {names=append(names,n)}
	sort.Slice(names,func(i,j int)bool {
		a,b:=t.functions[names[i]],t.functions[names[j]]
		if a.instructions!=b.instructions{return a.instructions>b.instructions}
		return names[i]<names[j]
	})
	fmt.Fprintln(out,"function                  calls   dispatches   peak operands")
	for _,n:=range names {
		f:=t.functions[n]
		fmt.Fprintf(out,"%-24s %6d %12d %15d\n",labTraceName(n),f.calls,f.instructions,f.peakStack)
	}
	fmt.Fprintln(out,"executed bytecodes:")
	for i,count:=range t.opcodes {
		if count>0 {fmt.Fprintf(out,"  %-7s %d\n",replOps[i],count)}
	}
}
// Limit comparisons to scalar values. Collection equality would require
// a separately specified graph-equivalence contract, not pointer identity.
func labScalarEqual(a,b Val) (same,comparable bool) {
	if a.K==1||a.K==3||b.K==1||b.K==3 {return false,false}
	if a.K!=b.K {return false,true}
	switch a.K {
	case 0:return math.Float64bits(a.N)==math.Float64bits(b.N),true
	case 2:return a.S==b.S,true
	case 4:return a.I==b.I,true
	default:return false,false
	}
}
func (s *replSession) traced(expr string,raw bool)(Val,*labTrace) {
	p:=s.compile(s.state,"return (\n"+expr+"\n);",raw)
	t:=newLabTrace()
	vm:=VM{p:p,limited:true,budget:s.budget,labPure:true,out:io.Discard,trace:t}
	return vm.run(replEntry,replClone(s.state.vals)),t
}
func (s *replSession) traceExpression(expr string,compare bool) error {
	return replRecover(func(){
		if strings.TrimSpace(expr)==""{fail("provide an expression")}
		replValidateTokens(replTokens(expr))
		fmt.Fprintln(s.out,"Isolated VM evaluation; computational builtins only.")
		if !compare {
			v,t:=s.traced(expr,false)
			fmt.Fprintln(s.out,"result:",replValue(v))
			t.print(s.out)
		} else {
			a,raw:=s.traced(expr,true)
			b,opt:=s.traced(expr,false)
			fmt.Fprintln(s.out,"raw result:      ",replValue(a))
			fmt.Fprintln(s.out,"optimized result:",replValue(b))
			if same,ok:=labScalarEqual(a,b);ok {
				if !same {fail("raw and optimized scalar results differ")}
				fmt.Fprintln(s.out,"scalar result: exact match")
			} else {fmt.Fprintln(s.out,"collection result: equivalence not checked")}
			fmt.Fprintf(s.out,"VM dispatches: raw %d -> optimized %d\n",raw.total,opt.total)
			fmt.Fprintf(s.out,"dispatch difference (raw - optimized): %d\n",raw.total-opt.total)
			fmt.Fprintln(s.out,"optimized execution:")
			opt.print(s.out)
		}
		fmt.Fprintln(s.out,"Counts exclude compilation and builtin internal work; not a speed benchmark. Session state unchanged.")
	})
}
