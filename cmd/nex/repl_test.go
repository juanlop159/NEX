package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)
func labTest(t *testing.T) (*replSession,*bytes.Buffer) {
	t.Helper()
	out:=new(bytes.Buffer)
	return &replSession{state:newReplState(),dir:t.TempDir(),out:out,budget:10000},out
}
func labCell(t *testing.T,s *replSession,src string) {
	t.Helper();if e:=s.cell(src);e!=nil {t.Fatalf("%q: %v",src,e)}
}
func TestLabStateAndExactIntegers(t *testing.T) {
	s,out:=labTest(t)
	labCell(t,s,"let n = i64(\"9007199254740993\")")
	labCell(t,s,"n = n + i64(1)")
	labCell(t,s,"n")
	if !strings.Contains(out.String(),"9007199254740994  : i64") {t.Fatal(out.String())}
	labCell(t,s,"fn twice(x) { return x+x; }")
	labCell(t,s,"twice(i64(21))")
	labCell(t,s,"fn twice(x) { return x+x+x; }")
	labCell(t,s,"twice(i64(14))")
	if strings.Count(out.String(),"42  : i64")!=2 {t.Fatal(out.String())}
	labCell(t,s,"fn main() { return twice(i64(14)); }")
	labCell(t,s,"main()")
	if !strings.Contains(out.String(),"Run it with main()") {t.Fatal(out.String())}
}
func TestLabTransactionAndAliases(t *testing.T) {
	s,out:=labTest(t)
	labCell(t,s,"let a=list(); let b=a; push(a,i64(19));")
	labCell(t,s,"push(b,i64(23));")
	labCell(t,s,"a[1]")
	if !strings.Contains(out.String(),"23  : i64") {t.Fatal(out.String())}
	if e:=s.cell("push(a,i64(99)); assert(0);");e==nil {t.Fatal("expected failure")}
	labCell(t,s,"len(b)")
	if !strings.Contains(out.String(),"2  : f64") {t.Fatal(out.String())}
	labCell(t,s,"push(a,a);")
	labCell(t,s,"len(a[2])")
	if !strings.Contains(out.String(),"3  : f64") {t.Fatal(out.String())}
	if _,e:=s.command(":undo");e!=nil {t.Fatal(e)}
	if s.state.vals[0].L!=s.state.vals[1].L {t.Fatal("alias lost")}
	if e:=s.cell("while 1 { }");e==nil||!strings.Contains(e.Error(),"budget") {t.Fatalf("expected budget error: %v",e)}
	if e:=s.cell("let n = missing");e==nil {t.Fatal("expected compile error")}
	labCell(t,s,"let n=7")
}
func TestLabNoReplayAndInspection(t *testing.T) {
	s,out:=labTest(t)
	path:=filepath.Join(t.TempDir(),"effect.txt")
	labCell(t,s,"write_text("+strconvQuote(path)+",\"first\");")
	if e:=os.WriteFile(path,[]byte("changed"),0600);e!=nil {t.Fatal(e)}
	labCell(t,s,"let n=42")
	if e:=s.inspect("write_text("+strconvQuote(path)+",\"wrong\")");e!=nil {t.Fatal(e)}
	b,e:=os.ReadFile(path);if e!=nil||string(b)!="changed" {t.Fatalf("effect replay or inspect execution: %q %v",b,e)}
	if !strings.Contains(out.String(),"bytecode | raw")||!strings.Contains(out.String(),"CALL") {t.Fatal(out.String())}
}
func strconvQuote(s string) string {return "\""+strings.ReplaceAll(strings.ReplaceAll(s,"\\","\\\\"),"\"","\\\"")+"\""}
func TestLabFramingAndPipe(t *testing.T) {
	for _,x:=range []string{"fn f(x) {","(1+2","\"abc","let a = list(\n# )"} {if !replIncomplete(x){t.Fatal(x)}}
	for _,x:=range []string{"\"{ }\"","# {","fn f(x) {return x;}","(]"} {if replIncomplete(x){t.Fatal(x)}}
	var out bytes.Buffer
	src:=":learn\nfn f(x) {\n return x+x;\n}\nf(i64(21))\n:begin\nlet a=1;\nlet b=2;\n:end\na+b\n:vars\n:quit\n"
	if e:=runREPL(strings.NewReader(src),&out);e!=nil {t.Fatal(e)}
	for _,want:=range []string{"01  Numbers","42  : i64","3  : f64","a = 1  : f64"} {if !strings.Contains(out.String(),want){t.Fatal(out.String())}}
}

func TestLabChallenges(t *testing.T) {
	s,out:=labTest(t)
	if _,e:=s.command(":learn es");e!=nil {t.Fatal(e)}
	if _,e:=s.command(":challenge 2");e!=nil {t.Fatal(e)}
	labCell(t,s,"fn square(x) { return x; }")
	if _,e:=s.command(":check");e!=nil {t.Fatal(e)}
	if !strings.Contains(out.String(),"1/3 checks passed"){t.Fatal(out.String())}
	labCell(t,s,"fn square(x) { return x*x; }")
	if _,e:=s.command(":check");e!=nil {t.Fatal(e)}
	if !strings.Contains(out.String(),"3/3 checks passed"){t.Fatal(out.String())}
	path:=filepath.Join(t.TempDir(),"blocked.txt")
	labCell(t,s,"fn square(x) { write_text("+strconvQuote(path)+",\"bad\"); return x*x; }")
	if _,e:=s.command(":check");e!=nil {t.Fatal(e)}
	if _,e:=os.Stat(path);!os.IsNotExist(e){t.Fatal("challenge performed external write")}
	if !strings.Contains(out.String(),"0/3 checks passed"){t.Fatal(out.String())}
}

func TestLabTraceCountsAndIsolation(t *testing.T) {
	s,out:=labTest(t)
	labCell(t,s,"fn twice(x) { return x+x; }")
	v,trace:=s.traced("twice(i64(21))",true)
	if v.K!=4||v.I!=42 {t.Fatal(replValue(v))}
	if trace.calls!=3||trace.maxDepth!=2 {t.Fatalf("calls/depth: %d/%d",trace.calls,trace.maxDepth)}
	// Twice consists of two GETs, ADD and RET along the executed path.
	if f:=trace.functions["twice"];f.calls!=1||f.instructions!=4 {t.Fatalf("twice trace: %+v",f)}
	var sum int64
	for _,n:=range trace.opcodes {sum+=n}
	if sum!=trace.total {t.Fatal("opcode sum mismatch")}
	if _,e:=s.command(":compare twice(i64(21))");e!=nil {t.Fatal(e)}
	if !strings.Contains(out.String(),"scalar result: exact match"){t.Fatal(out.String())}
	labCell(t,s,"let a=list(); push(a,i64(42));")
	if _,e:=s.command(":trace pop(a)");e!=nil {t.Fatal(e)}
	if len(*s.state.vals[0].L)!=1 {t.Fatal("trace mutated session")}
	path:=filepath.Join(t.TempDir(),"blocked.txt")
	if _,e:=s.command(":trace write_text("+strconvQuote(path)+",\"bad\")");e==nil {t.Fatal("trace allowed write")}
	if _,e:=os.Stat(path);!os.IsNotExist(e){t.Fatal("trace wrote file")}
	if _,e:=s.command(":trace");e==nil {t.Fatal("empty trace accepted")}
}
func TestLabScalarComparison(t *testing.T) {
	for _,pair:=range [][2]Val{
		{number(0),number(0)},
		{intVal(9007199254740993),intVal(9007199254740993)},
		{stringval("NEX"),stringval("NEX")},
	} {if same,ok:=labScalarEqual(pair[0],pair[1]);!same||!ok {t.Fatal(pair)}}
	if same,ok:=labScalarEqual(intVal(1),number(1));same||!ok {t.Fatal("type mismatch ignored")}
	if _,ok:=labScalarEqual(listval(),listval());ok {t.Fatal("unsupported graph comparison claimed")}
}

func TestLabSnapshotRoundTrip(t *testing.T) {
	s,out:=labTest(t)
	labCell(t,s,"let a=list(); let b=a; push(a,i64(\"9007199254740993\")); push(a,a);")
	labCell(t,s,"let z=array(2); let q=z; z[1]=7;")
	labCell(t,s,"let word=\"NEX\"")
	labCell(t,s,"fn twice(x) { return x+x; }")
	path:=filepath.Join(t.TempDir(),"state.nexlab")
	if e:=s.saveSnapshot(path);e!=nil {t.Fatal(e)}
	if e:=s.saveSnapshot(path);e==nil {t.Fatal("overwrote snapshot")}
	s.state=newReplState()
	if e:=s.loadSnapshot(path);e!=nil {t.Fatal(e)}
	v:=s.state.vals
	if v[0].L!=v[1].L||(*v[0].L)[1].L!=v[0].L||&v[2].A[0]!=&v[3].A[0] {t.Fatal("alias or cycle lost")}
	if (*v[0].L)[0].I!=9007199254740993||v[2].A[1]!=7||v[4].S!="NEX" {t.Fatal("value lost")}
	labCell(t,s,"twice(i64(21))")
	if e:=s.showMemory();e!=nil {t.Fatal(e)}
	for _,x:=range []string{"42  : i64","a -> list #1","b -> list #1","[1] -> list #1","z -> array #2","q -> array #2"} {if !strings.Contains(out.String(),x){t.Fatal(out.String())}}
}
func TestLabSnapshotRejectAndNoReplay(t *testing.T) {
	s,_:=labTest(t)
	path:=filepath.Join(t.TempDir(),"state.nexlab")
	effect:=filepath.Join(t.TempDir(),"effect")
	labCell(t,s,"let n=i64(42)")
	labCell(t,s,"fn main() { write_text("+strconvQuote(effect)+",\"bad\"); return 0; }")
	if e:=s.saveSnapshot(path);e!=nil {t.Fatal(e)}
	if e:=s.loadSnapshot(path);e!=nil {t.Fatal(e)}
	if _,e:=os.Stat(effect);!os.IsNotExist(e){t.Fatal("replayed code")}
	for _,bad:=range []string{
		`{"Format":"NEXLAB1","Names":["n"],"Values":[{"Kind":3,"Ref":99}]}`,
		`{"Format":"NEXLAB1","Names":["n","n"],"Values":[{"Kind":0},{"Kind":0}]}`,
		`{"Format":"NEXLAB1","Functions":{"f":"fn f() {return 0;} use \"bad.nex\";"}}`,
		`{"Format":"NEXLAB1","Unexpected":1}`,
		`{"Format":"NEXLAB1"} {}`,
	} {
		badPath:=filepath.Join(t.TempDir(),"bad")
		if e:=os.WriteFile(badPath,[]byte(bad),0600);e!=nil {t.Fatal(e)}
		if e:=s.loadSnapshot(badPath);e==nil {t.Fatal("accepted invalid snapshot",bad)}
		if s.state.vals[0].I!=42 {t.Fatal("failed load changed state")}
	}
}
