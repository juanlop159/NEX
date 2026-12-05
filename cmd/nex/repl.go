package main

import (
	"bufio"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// The interactive adapter calls the same NEX-written frontend as nex run.
// Only cell framing, session ownership and terminal presentation live here.
const replEntry = "__nex_repl_cell"
const replPrefix = "__nex_repl_"
const replBudget int64 = 1_000_000
const replMaxSource = 256 * 1024

type replState struct {
	names []string
	vals []Val
	functions map[string]string
}
type replSession struct {
	state replState
	previous *replState
	history []string
	out io.Writer
	dir string
	budget int64
	challenge int
}
func newReplState() replState { return replState{functions: map[string]string{}} }

func replRecover(fn func()) (err error) {
	defer func() {
		if v := recover(); v != nil { err = fmt.Errorf("%v", v) }
	}()
	fn()
	return nil
}

// Clone one graph per cell, preserving list cycles and aliasing of arrays.
// Old state is never mutated by the executing cell. File I/O and printed
// output are external effects and are explicitly not transactional.
func replClone(vals []Val) []Val {
	lists := map[*[]Val]*[]Val{}
	arrays := map[*float64][]float64{}
	var clone func(Val) Val
	clone = func(v Val) Val {
		if v.K == 1 && len(v.A) > 0 {
			key := &v.A[0]
			if a, ok := arrays[key]; ok { v.A = a } else {
				v.A = append([]float64(nil), v.A...)
				arrays[key] = v.A
			}
		}
		if v.K == 3 {
			key := v.L
			if a, ok := lists[key]; ok { v.L = a } else {
				a := make([]Val, len(*key))
				lists[key] = &a
				v.L = &a
				for i, x := range *key { a[i] = clone(x) }
			}
		}
		return v
	}
	out := make([]Val,len(vals))
	for i,v := range vals { out[i]=clone(v) }
	return out
}

func replKeys(m map[string]string) []string {
	keys := make([]string,0,len(m))
	for k := range m { keys=append(keys,k) }
	sort.Strings(keys)
	return keys
}

func replValue(v Val) string {
	switch v.K {
	case 0: return strconv.FormatFloat(v.N,'g',-1,64)+"  : f64"
	case 4: return strconv.FormatInt(v.I,10)+"  : i64"
	case 2:
		s:=v.S; suffix:=""
		if len(s)>160 { s=s[:160]; suffix="..." }
		return fmt.Sprintf("%q%s  : string (%d bytes)",s,suffix,len(v.S))
	case 1: return fmt.Sprintf("array[%d]  : f64 array",len(v.A))
	case 3: return fmt.Sprintf("list[%d]  : list",len(*v.L))
	default: return "unknown value"
	}
}

// The completion scanner handles only framing. Syntax and semantics remain
// the responsibility of the actual NEX compiler.
func replIncomplete(src string) bool {
	stack:=[]rune{}
	quoted,escaped,comment:=false,false,false
	for _,c:=range src {
		if comment { if c=='\n' {comment=false};continue }
		if quoted {
			if escaped {escaped=false;continue}
			if c=='\\' {escaped=true;continue}
			if c=='"' {quoted=false}
			continue
		}
		switch c {
		case '#':comment=true
		case '"':quoted=true
		case '(','[','{':stack=append(stack,c)
		case ')',']','}':
			if len(stack)==0 {return false}
			last:=stack[len(stack)-1]
			if (c==')'&&last!='(')||(c==']'&&last!='[')||(c=='}'&&last!='{'){return false}
			stack=stack[:len(stack)-1]
		}
	}
	return quoted||len(stack)>0
}

func replTokens(src string) []Token {
	t:=lex(src)
	return t[:len(t)-1]
}

func replValidateTokens(t []Token) {
	for _,tok:=range t {
		if tok.Kind=='i'&&strings.HasPrefix(tok.S,replPrefix) {fail("identifier prefix %s is reserved in the lab",replPrefix)}
	}
}

func (s *replSession) compile(st replState, body string, raw bool) *Program {
	var src strings.Builder
	for _,k:=range replKeys(st.functions) {src.WriteString(st.functions[k]);src.WriteByte('\n')}
	if _,ok:=st.functions["main"];!ok {src.WriteString("fn main() { return 0; }\n")}
	src.WriteString("fn "+replEntry+"("+strings.Join(st.names,",")+") {\n")
	src.WriteString(body)
	src.WriteString("\n}\n")
	if src.Len()>replMaxSource {fail("session source exceeds %d bytes; use :reset",replMaxSource)}
	path:=filepath.Join(s.dir,"cell.nex")
	if err:=os.WriteFile(path,[]byte(src.String()),0600);err!=nil {fail("%v",err)}
	entry:="compile_nex";if raw {entry="compile_nex_raw"}
	return selfCompileMode(path,entry)
}

func (s *replSession) commit(next replState, src string) {
	old:=s.state
	s.previous=&old
	s.state=next
	s.history=append(s.history,src)
	if len(s.history)>64 {s.history=s.history[len(s.history)-64:]}
}

func (s *replSession) cell(src string) error {
	return replRecover(func(){
		t:=replTokens(src)
		if len(t)==0 {return}
		replValidateTokens(t)
		if t[0].S=="fn" {
			if len(t)<2||t[1].Kind!='i' {fail("expected function name")}
			name:=t[1].S
			// One complete function per cell; reject a second top-level fn.
			depth:=0
			for i,tok:=range t {
				if tok.Kind=='q' {continue}
				if depth==0&&i>0&&tok.S=="fn" {fail("define one function per cell")}
				if tok.S=="{" {depth++};if tok.S=="}" {depth--}
			}
			next:=s.state
			next.functions=map[string]string{}
			for k,v:=range s.state.functions {next.functions[k]=v}
			next.functions[name]=src
			p:=s.compile(next,"return 0;",false)
			if len(p.Functions)!=len(next.functions)+1+boolInt(next.functions["main"]=="") {fail("one function definition per cell; imports are not supported yet")}
			s.commit(next,src)
			fmt.Fprintf(s.out,"defined %s(%d parameters)\n",name,p.Functions[name].Params)
			if name=="main" {fmt.Fprintln(s.out,"Run it with main()")}
			return
		}
		next:=s.state
		next.names=append([]string(nil),s.state.names...)
		next.vals=replClone(s.state.vals)
		depth:=0;statement:=false;hasReturn:=false
		for i,tok:=range t {
			if tok.Kind=='q' {continue}
			if tok.S=="return" {hasReturn=true}
			if depth==0 {
				switch tok.S {
				case "let":
					statement=true
					if i+1>=len(t)||t[i+1].Kind!='i' {fail("expected variable name")}
					name:=t[i+1].S
					for _,old:=range next.names {if old==name {fail("variable %s already exists; use assignment",name)}}
					next.names=append(next.names,name)
				case "if","while","=",";":statement=true
				case "use","fn":fail("imports and mixed function cells are not supported yet")
				}
			}
			if tok.S=="{" {depth++};if tok.S=="}" {depth--}
		}
		if hasReturn {fail("return belongs inside a function; enter an expression instead")}
		body:=""
		if statement {
			body=src+"\n"
			last:=t[len(t)-1].S
			if last!=";"&&last!="}" {body+=";\n"}
			body+="let "+replPrefix+"result = 0;\n"
		} else {
			body="let "+replPrefix+"result = (\n"+src+"\n);\n"
		}
		// Existing bindings are parameters; new bindings are local declarations.
		// Return a list of the value and every binding, preserving shared references.
		body+="let "+replPrefix+"state = list();\n"
		body+="push("+replPrefix+"state,"+replPrefix+"result);\n"
		for _,name:=range next.names {body+="push("+replPrefix+"state,"+name+");\n"}
		body+="return "+replPrefix+"state;"
		p:=s.compile(s.state,body,false)
		vm:=VM{p:p,start:time.Now(),limited:true,budget:s.budget,out:s.out}
		result:=*vm.run(replEntry,next.vals).list()
		if len(result)!=len(next.names)+1 {fail("invalid cell state")}
		next.vals=append([]Val(nil),result[1:]...)
		s.commit(next,src)
		if !statement {fmt.Fprintln(s.out,replValue(result[0]))}
	})
}
func boolInt(v bool) int {if v {return 1};return 0}

var replOps=[]string{"NUM","STR","GET","SET","ADD","SUB","MUL","DIV","MOD","NEG","NOT","EQ","NE","LT","LE","GT","GE","JMP","JZ","CALL","RET","POP","INDEX","STORE","DUP","JNZ"}

func (s *replSession) inspect(expr string) error {
	return replRecover(func(){
		t:=replTokens(expr);if len(t)==0 {fail("usage: :inspect expression")}
		replValidateTokens(t)
		// Inspect only; no VM execution and no session mutation.
		body:="return (\n"+expr+"\n);"
		raw:=s.compile(s.state,body,true)
		opt:=s.compile(s.state,body,false)
		a,b:=raw.Functions[replEntry],opt.Functions[replEntry]
		fmt.Fprintf(s.out,"bytecode | raw %d -> optimized %d instructions\n",len(a.Code),len(b.Code))
		fmt.Fprintln(s.out,"raw mode still folds constants; counts include the compiler's return path.")
		for i,op:=range b.Code {
			name:=replOps[op.Op]
			switch op.Op {
			case Num:fmt.Fprintf(s.out,"%04d  %-7s %g\n",i,name,op.N)
			case Str:fmt.Fprintf(s.out,"%04d  %-7s %q\n",i,name,op.S)
			case Call:fmt.Fprintf(s.out,"%04d  %-7s %s / %d\n",i,name,op.S,op.A)
			case Get,Set,Jmp,Jz,Jnz:fmt.Fprintf(s.out,"%04d  %-7s %d\n",i,name,op.A)
			default:fmt.Fprintf(s.out,"%04d  %s\n",i,name)
			}
		}
	})
}

func (s *replSession) command(line string) (quit bool,err error) {
	cmd,arg,_:=strings.Cut(strings.TrimSpace(line)," ")
	arg=strings.TrimSpace(arg)
	switch cmd {
	case ":quit",":exit":return true,nil
	case ":help":
		fmt.Fprintln(s.out,"NEX LAB | commands\n  :learn [es]        small experiments to try\n  :challenge [1-5]   practice with verified exercises\n  :check             check the selected exercise\n  :vars              inspect current values and types\n  :functions         show defined functions\n  :inspect EXPR      show actual compiled bytecode, without execution\n  :trace EXPR        execute a computational expression in isolation\n  :compare EXPR      compare raw and optimized execution counts\n  :memory            inspect actual list/array references\n  :save PATH         save a new session snapshot\n  :load PATH         restore a trusted snapshot without replay\n  :history           recent successful source cells (memory only)\n  :undo              restore previous in-memory state\n  :reset             clear session\n  :begin / :end      enter a multi-line cell explicitly\n  :cancel            discard unfinished input\n  :quit              leave the lab")
	case ":learn":
		if arg=="es" {
			fmt.Fprintln(s.out,"01  Números      i64(19) + i64(23)\n02  Variables    let n = i64(7)\n                 n = n * i64(6)\n                 n\n03  Funciones    fn twice(x) { return x + x; }\n                 twice(i64(21))\n04  Listas       let a = list()\n                 push(a, i64(42));\n                 a[0]\n05  Texto        let word = \"NEX\"\n                 i64(word[1])\n06  Compilador   :inspect twice(i64(21))\nUsa :challenge para practicar. El punto y coma suprime el resultado de una expresión. Los índices de la VM son números ordinarios.")
			return false,nil
		}
		fmt.Fprintln(s.out,"01  Numbers      i64(19) + i64(23)\n02  Bindings     let n = i64(7)\n                 n = n * i64(6)\n                 n\n03  Functions    fn twice(x) { return x + x; }\n                 twice(i64(21))\n04  Lists        let a = list()\n                 push(a, i64(42));\n                 a[0]\n05  Text         let word = \"NEX\"\n                 i64(word[1])\n06  Compiler     :inspect twice(i64(21))\nUse a semicolon to suppress an expression result. VM indices use ordinary numbers. State lives in memory; files and printed output are not undone.")
	case ":challenge":return false,s.chooseChallenge(arg)
	case ":check":return false,s.checkChallenge()
	case ":vars":
		if len(s.state.names)==0 {fmt.Fprintln(s.out,"no bindings")}
		for i,name:=range s.state.names {fmt.Fprintf(s.out,"%s = %s\n",name,replValue(s.state.vals[i]))}
	case ":functions":
		if len(s.state.functions)==0 {fmt.Fprintln(s.out,"no functions")}
		for _,k:=range replKeys(s.state.functions) {fmt.Fprintln(s.out,s.state.functions[k])}
	case ":inspect":return false,s.inspect(arg)
	case ":trace":return false,s.traceExpression(arg,false)
	case ":compare":return false,s.traceExpression(arg,true)
	case ":memory":return false,s.showMemory()
	case ":save":return false,s.saveSnapshot(arg)
	case ":load":return false,s.loadSnapshot(arg)
	case ":history":
		for i,x:=range s.history {fmt.Fprintf(s.out,"%02d  %s\n",i+1,x)}
	case ":undo":
		if s.previous==nil {fmt.Fprintln(s.out,"nothing to undo")}else {
			s.state=*s.previous;s.previous=nil
			fmt.Fprintln(s.out,"previous in-memory state restored (external effects unchanged)")
		}
	case ":reset":
		s.state=newReplState();s.previous=nil;s.history=nil;s.challenge=0
		fmt.Fprintln(s.out,"session cleared")
	default:return false,fmt.Errorf("unknown command %s; type :help",cmd)
	}
	return false,nil
}

func runREPL(in io.Reader,out io.Writer) error {
	dir,err:=os.MkdirTemp("","nex-lab-")
	if err!=nil {return err}
	defer os.RemoveAll(dir)
	s:=replSession{state:newReplState(),out:out,dir:dir,budget:replBudget}
	interactive:=false
	if f,ok:=in.(*os.File);ok {if info,e:=f.Stat();e==nil {interactive=info.Mode()&os.ModeCharDevice!=0}}
	if interactive {
		fmt.Fprintf(out,"NEX / LAB  %s\n",version)
		fmt.Fprintln(out,"An interactive notebook for code.\nNEX compiler · VM execution · session state in memory\n:learn  first experiments    :help  all commands")
	}
	scanner:=bufio.NewScanner(in);scanner.Buffer(make([]byte,4096),replMaxSource)
	var pending strings.Builder
	explicit:=false
	for {
		if interactive {if pending.Len()>0||explicit {fmt.Fprint(out," ... ")}else {fmt.Fprint(out,"nex> ")}}
		if !scanner.Scan(){break}
		line:=scanner.Text();trim:=strings.TrimSpace(line)
		if trim==":cancel" {pending.Reset();explicit=false;fmt.Fprintln(out,"input discarded");continue}
		if pending.Len()==0&&!explicit&&trim==":begin" {explicit=true;continue}
		if explicit&&trim==":end" {explicit=false;line=""}else {
			if pending.Len()==0&&!explicit&&strings.HasPrefix(trim,":") {
				quit,e:=s.command(trim);if e!=nil {fmt.Fprintln(out,"error:",e)}
				if quit {return nil};continue
			}
			if pending.Len()+len(line)+1>replMaxSource {pending.Reset();explicit=false;fmt.Fprintln(out,"error: cell too large");continue}
			pending.WriteString(line);pending.WriteByte('\n')
			if explicit||replIncomplete(pending.String()) {continue}
		}
		cell:=strings.TrimSpace(pending.String());pending.Reset()
		if cell=="" {continue}
		if e:=s.cell(cell);e!=nil {fmt.Fprintln(out,"error:",e)}
	}
	if scanner.Err()!=nil {return scanner.Err()}
	if pending.Len()>0||explicit {return fmt.Errorf("unfinished cell at end of input")}
	return nil
}
