package main

import (
	"fmt"
	"io"
	"strconv"
)

type labCase struct {
	expr string
	want Val
}
type labLesson struct {
	title string
	instructions string
	cases []labCase
}

// Each check compares real execution to independently specified expected
// results. It is an exercise checker, not a proof for all possible inputs.
var labLessons = []labLesson{
	{"Exact integers / Enteros exactos", "Create a binding named exact with the i64 value 9007199254740993. / Crea la variable exact con ese entero exacto. Hint: i64 accepts decimal strings.", []labCase{
		{"exact", Val{K:4,I:9007199254740993}},
		{"exact+i64(1)",Val{K:4,I:9007199254740994}},
	}},
	{"Functions / Funciones","Define square(x), returning x multiplied by itself. / Define square(x), que devuelva x al cuadrado.",[]labCase{
		{"square(i64(0))",Val{K:4,I:0}},{"square(i64(-7))",Val{K:4,I:49}},{"square(i64(21))",Val{K:4,I:441}},
	}},
	{"Collections / Colecciones","Create a list named values containing the i64 values 19 and 23, in that order. / Crea values con esos dos enteros.",[]labCase{
		{"len(values)",Val{N:2}},{"values[0]",Val{K:4,I:19}},{"values[1]",Val{K:4,I:23}},
	}},
	{"Text / Texto","Define byte_at(s,i) returning the byte at index i converted to i64. / Define byte_at(s,i), que devuelva el byte en esa posición como i64. Indices are ordinary VM numbers.",[]labCase{
		{"byte_at(\"NEX\",1)",Val{K:4,I:69}},{"byte_at(\"a\",0)",Val{K:4,I:97}},{"byte_at(\"mañana\",2)",Val{K:4,I:195}},
	}},
	{"Recursion / Recursividad","Define fact(n), the factorial of a nonnegative i64. / Define fact(n), el factorial de un i64 no negativo.",[]labCase{
		{"fact(i64(0))",Val{K:4,I:1}},{"fact(i64(1))",Val{K:4,I:1}},{"fact(i64(5))",Val{K:4,I:120}},{"fact(i64(20))",Val{K:4,I:2432902008176640000}},
	}},
}
func (s *replSession) chooseChallenge(arg string) error {
	if arg=="" {
		for i,l:=range labLessons {fmt.Fprintf(s.out,"%d  %s\n",i+1,l.title)}
		fmt.Fprintln(s.out,"Choose :challenge 1, then solve in normal cells and use :check.")
		return nil
	}
	n,e:=strconv.Atoi(arg)
	if e!=nil||n<1||n>len(labLessons){return fmt.Errorf("choose :challenge 1-%d",len(labLessons))}
	s.challenge=n
	l:=labLessons[n-1]
	fmt.Fprintf(s.out,"%02d / %s\n%s\nType :check when ready.\n",n,l.title,l.instructions)
	return nil
}
func (s *replSession) checkChallenge() error {
	if s.challenge==0{return fmt.Errorf("choose a challenge first")}
	l:=labLessons[s.challenge-1]
	passed:=0
	for i,c:=range l.cases {
		var got Val
		err:=replRecover(func(){
			p:=s.compile(s.state,"return ("+c.expr+");",false)
			vm:=VM{p:p,limited:true,budget:s.budget,labPure:true,out:io.Discard}
			got=vm.run(replEntry,replClone(s.state.vals))
		})
		if err!=nil {fmt.Fprintf(s.out,"FAIL %d  %s | %v\n",i+1,c.expr,err);continue}
		if got.K==c.want.K && equal(got,c.want) {passed++;fmt.Fprintf(s.out,"PASS %d  %s\n",i+1,c.expr)} else {
			fmt.Fprintf(s.out,"FAIL %d  %s | expected %s, got %s\n",i+1,c.expr,replValue(c.want),replValue(got))
		}
	}
	fmt.Fprintf(s.out,"%d/%d checks passed\n",passed,len(l.cases))
	return nil
}
