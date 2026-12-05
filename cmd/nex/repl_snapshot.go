package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
)

const labSnapshotFormat = "NEXLAB1"
const labSnapshotBytes = 8 * 1024 * 1024
const labSnapshotItems = 100000

// Graph references are stable within a snapshot, never process addresses.
// Strings are stored as bytes (base64 in JSON), including non-UTF8 data.
// Floating values use their exact IEEE 754 bits, including NaN and -0.
type labAtom struct {
	Kind byte
	Bits uint64
	Int int64
	Bytes []byte
	Ref int
}
type labNode struct {
	Kind byte
	Items []labAtom
	Bits []uint64
}
type labSnapshot struct {
	Format string
	Names []string
	Values []labAtom
	Functions map[string]string
	Nodes []labNode
}
func labEncode(st replState) *labSnapshot {
	snap:=&labSnapshot{Format:labSnapshotFormat,Names:st.names,Functions:st.functions}
	lists:=map[*[]Val]int{}
	arrays:=map[*float64]int{}
	queue:=[]Val{}
	items:=0
	bytesUsed:=0
	account:=func(n int){if n<0||n>labSnapshotItems-items {fail("snapshot exceeds item limit")};items+=n}
	accountBytes:=func(n int){if n<0||n>labSnapshotBytes-bytesUsed {fail("snapshot exceeds byte limit")};bytesUsed+=n}
	for _,n:=range st.names {accountBytes(len(n))}
	for n,src:=range st.functions {accountBytes(len(n));accountBytes(len(src))}
	atom:=func(v Val) labAtom {
		account(1)
		a:=labAtom{Kind:v.K}
		switch v.K {
		case 0:a.Bits=math.Float64bits(v.N)
		case 4:a.Int=v.I
		case 2:accountBytes(len(v.S));a.Bytes=[]byte(v.S)
		case 1,3:
			id,ok:=0,false
			if v.K==3 {id,ok=lists[v.L]}else if len(v.A)>0 {id,ok=arrays[&v.A[0]]}
			if !ok {
				id=len(queue)
				if id>=labSnapshotItems {fail("snapshot exceeds node limit")}
				queue=append(queue,v)
				if v.K==3 {lists[v.L]=id}else if len(v.A)>0 {arrays[&v.A[0]]=id}
			}
			a.Ref=id
		default:fail("unsupported snapshot value kind")
		}
		return a
	}
	for _,v:=range st.vals {snap.Values=append(snap.Values,atom(v))}
	for i:=0;i<len(queue);i++ {
		v:=queue[i];node:=labNode{Kind:v.K}
		if v.K==3 {
			for _,x:=range *v.L {node.Items=append(node.Items,atom(x))}
		}else{
			account(len(v.A));node.Bits=make([]uint64,len(v.A))
			for j,x:=range v.A {node.Bits[j]=math.Float64bits(x)}
		}
		snap.Nodes=append(snap.Nodes,node)
	}
	return snap
}
func labName(name string) {
	t:=replTokens(name)
	if len(t)!=1||t[0].Kind!='i'||t[0].S!=name {fail("invalid snapshot identifier")}
	replValidateTokens(t)
}
func labDefinition(name,src string) {
	labName(name)
	t:=replTokens(src);replValidateTokens(t)
	if len(t)<6||t[0].S!="fn"||t[1].S!=name||t[2].S!="(" {fail("invalid snapshot function %s",name)}
	depth:=0;body:=false
	for i,tok:=range t {
		if tok.Kind=='q' {continue}
		if tok.S=="use"||i>0&&tok.S=="fn" {fail("snapshot imports or mixed definitions not allowed")}
		if tok.S=="{" {body=true;depth++}
		if tok.S=="}" {
			depth--
			if depth<0||depth==0&&i!=len(t)-1 {fail("invalid snapshot function boundary")}
		}
	}
	if !body||depth!=0 {fail("invalid snapshot function body")}
}
func labDecode(snap *labSnapshot) replState {
	if snap.Format!=labSnapshotFormat||len(snap.Names)!=len(snap.Values)||len(snap.Nodes)>labSnapshotItems {fail("invalid snapshot format or size")}
	if len(snap.Names)>4096||len(snap.Functions)>4096 {fail("snapshot binding/function limit")}
	st:=newReplState()
	seen:=map[string]bool{}
	for _,name:=range snap.Names {
		labName(name);if seen[name]{fail("duplicate snapshot binding")}
		seen[name]=true;st.names=append(st.names,name)
	}
	for name,src:=range snap.Functions {labDefinition(name,src);st.functions[name]=src}
	items:=len(snap.Values)
	if items>labSnapshotItems {fail("snapshot item limit")}
	nodes:=make([]Val,len(snap.Nodes))
	for i,n:=range snap.Nodes {
		count:=len(n.Items)+len(n.Bits)
		if count>labSnapshotItems-items {fail("snapshot item limit")}
		items+=count
		switch n.Kind {
		case 1:
			if len(n.Items)!=0 {fail("invalid array node")}
			a:=make([]float64,len(n.Bits));for j,b:=range n.Bits {a[j]=math.Float64frombits(b)}
			nodes[i]=Val{K:1,A:a}
		case 3:
			if len(n.Bits)!=0 {fail("invalid list node")}
			a:=make([]Val,len(n.Items));nodes[i]=Val{K:3,L:&a}
		default:fail("invalid snapshot node kind")
		}
	}
	decode:=func(a labAtom) Val {
		switch a.Kind {
		case 0:return number(math.Float64frombits(a.Bits))
		case 4:return intVal(a.Int)
		case 2:return stringval(string(a.Bytes))
		case 1,3:
			if a.Ref<0||a.Ref>=len(nodes)||nodes[a.Ref].K!=a.Kind {fail("invalid snapshot reference")}
			return nodes[a.Ref]
		default:fail("invalid snapshot atom kind")
		}
		return Val{}
	}
	for i,n:=range snap.Nodes {if n.Kind==3 {for j,a:=range n.Items {(*nodes[i].L)[j]=decode(a)}}}
	for _,a:=range snap.Values {st.vals=append(st.vals,decode(a))}
	return st
}
func (s *replSession) saveSnapshot(path string) error {
	return replRecover(func(){
		if strings.TrimSpace(path)=="" {fail("usage: :save PATH")}
		data,err:=json.Marshal(labEncode(s.state));if err!=nil {fail("%v",err)}
		if len(data)>labSnapshotBytes {fail("snapshot exceeds file size limit")}
		// Commit a complete file without overwriting existing paths. Temporary
		// file and target share a directory so the hard link is atomic.
		f,err:=os.CreateTemp(filepath.Dir(path),".nexlab-");if err!=nil {fail("%v",err)}
		tmp:=f.Name();defer os.Remove(tmp);defer f.Close()
		if _,err=f.Write(data);err!=nil {fail("%v",err)}
		if err=f.Sync();err!=nil {fail("%v",err)}
		if err=f.Close();err!=nil {fail("%v",err)}
		if err=os.Link(tmp,path);err!=nil {fail("cannot create snapshot: %v",err)}
		fmt.Fprintf(s.out,"saved %d bytes | %s\n",len(data),path)
	})
}
func (s *replSession) loadSnapshot(path string) error {
	return replRecover(func(){
		if strings.TrimSpace(path)=="" {fail("usage: :load PATH")}
		info,err:=os.Stat(path);if err!=nil {fail("%v",err)}
		if !info.Mode().IsRegular()||info.Size()>labSnapshotBytes {fail("snapshot must be a regular file of at most 8 MiB")}
		f,err:=os.Open(path);if err!=nil {fail("%v",err)};defer f.Close()
		data,err:=io.ReadAll(io.LimitReader(f,labSnapshotBytes+1));if err!=nil {fail("%v",err)}
		if len(data)>labSnapshotBytes {fail("snapshot exceeds file size limit")}
		var snap labSnapshot
		decoder:=json.NewDecoder(bytes.NewReader(data));decoder.DisallowUnknownFields()
		if err=decoder.Decode(&snap);err!=nil {fail("invalid snapshot: %v",err)}
		var extra any;if decoder.Decode(&extra)!=io.EOF {fail("unexpected data after snapshot")}
		next:=labDecode(&snap)
		p:=s.compile(next,"return 0;",false)
		if len(p.Functions)!=len(next.functions)+1+boolInt(next.functions["main"]=="") {fail("snapshot function mismatch")}
		// Compile for validation only. Never execute restored source.
		s.commit(next,":load "+path)
		fmt.Fprintf(s.out,"restored %d bindings, %d functions | no code replayed\n",len(next.names),len(next.functions))
	})
}
func labRef(a labAtom) string {
	switch a.Kind {
	case 1:return fmt.Sprintf("array #%d",a.Ref+1)
	case 3:return fmt.Sprintf("list #%d",a.Ref+1)
	case 0:return replValue(number(math.Float64frombits(a.Bits)))
	case 4:return replValue(intVal(a.Int))
	case 2:return replValue(stringval(string(a.Bytes)))
	default:return "invalid"
	}
}
func (s *replSession) showMemory() error {
	return replRecover(func(){
		snap:=labEncode(s.state)
		fmt.Fprintln(s.out,"Session graph | logical object IDs, not memory addresses")
		for i,a:=range snap.Values {fmt.Fprintf(s.out,"  %s -> %s\n",snap.Names[i],labRef(a))}
		for i,n:=range snap.Nodes {
			if i>=128 {fmt.Fprintln(s.out,"  ... remaining objects omitted");break}
			if n.Kind==1 {fmt.Fprintf(s.out,"  array #%d | %d elements\n",i+1,len(n.Bits));continue}
			fmt.Fprintf(s.out,"  list #%d | %d elements\n",i+1,len(n.Items))
			for j,a:=range n.Items {
				if j>=16 {fmt.Fprintln(s.out,"    ... remaining elements omitted");break}
				fmt.Fprintf(s.out,"    [%d] -> %s\n",j,labRef(a))
			}
		}
		fmt.Fprintf(s.out,"%d bindings | %d collection objects\n",len(snap.Values),len(snap.Nodes))
	})
}
