import platform,struct,subprocess,tempfile,pathlib,random
root=pathlib.Path(__file__).resolve().parents[1]; exe=root/"bin"/("nex-darwin-arm64" if platform.system()=="Darwin" else "nex-linux-amd64"); backend=root/"core/native.nex"
MASK=2**64-1
S=lambda x:(x+2**63)%2**64-2**63
# Independent small instruction interpreter, not physical ARM execution.
def simulate(data, max_stack=None):
 n=struct.unpack_from('<Q',data,80)[0] # LC_SEGMENT_64 filesize
 assert n%4==0
 words=struct.unpack_from('<'+'I'*(n//4),data,312)
 r=[0]*32; r[30]=MASK; mem={}; sp=0x1000000; v=eq=lt=lo=False; pc=0; steps=0
 while pc<len(words):
  steps+=1; assert steps<1000000, "instruction limit"
  if max_stack is not None: assert 0x1000000-sp<=max_stack, 'stack budget exceeded'
  w=words[pc];pc+=1
  if w==0xa9bf7bfd:
   sp-=16;mem[sp]=r[29];mem[sp+8]=r[30]
  elif w==0x910003fd:r[29]=sp
  elif w==0xa8c17bfd:
   r[29]=mem[sp];r[30]=mem[sp+8];sp+=16
  elif w&0xffc003ff==0xd10003ff: sp-=(w>>10)&4095
  elif w&0xffc003ff==0x910003ff: sp+=(w>>10)&4095
  elif w&0xffc003ff==0x910003e9:r[9]=sp+((w>>10)&4095)
  elif w&0xffc003ff==0x390003e9:mem[sp+((w>>10)&4095)]=r[9]&255
  elif w==0x9100212b:r[11]=r[9]+8
  elif w==0x386a6969:r[9]=mem[r[11]+r[10]]&255
  elif w==0xf940012a:r[10]=mem[r[9]]
  elif w==0xf940012b:r[11]=mem[r[9]]
  elif w==0xf100815f:lo=r[10]<32;eq=r[10]==32
  elif w==0xeb0b015f:lo=r[10]<r[11];eq=r[10]==r[11]
  elif w==0x8b0a0d2b:r[11]=(r[9]+8*r[10])&MASK
  elif w==0xf900056c:mem[r[11]+8]=r[12]
  elif w==0xf9400569:r[9]=mem[r[11]+8]
  elif w==0x9100054a:r[10]+=1
  elif w==0xd100054a:r[10]-=1
  elif w==0xf900012a:mem[r[9]]=r[10]
  elif w&0xff80001f==0xd2800009: r[9]=((w>>5)&65535)<<(((w>>21)&3)*16)
  elif w&0xff80001f==0xf2800009:
   shift=((w>>21)&3)*16;r[9]=(r[9]&~(65535<<shift))|(((w>>5)&65535)<<shift)
  elif w&0xffc003e0==0xf90003e0:mem[sp+8*((w>>10)&4095)]=0 if w&31==31 else r[w&31]
  elif w&0xffc003e0==0xf94003e0:r[w&31]=mem[sp+8*((w>>10)&4095)]
  elif w in (0xab0a0129,0xeb0a0129,0xeb0903e9):
   x=S(r[9])+S(r[10]) if w==0xab0a0129 else S(r[9])-S(r[10]) if w==0xeb0a0129 else -S(r[9]);v=not -2**63<=x<2**63;r[9]=x&MASK
  elif w==0x9b0a7d2b:r[11]=(S(r[9])*S(r[10]))&MASK
  elif w==0x9b4a7d2c:r[12]=((S(r[9])*S(r[10]))>>64)&MASK
  elif w==0xeb8bfd9f:eq=S(r[12])==(S(r[11])>>63)
  elif w==0xf100015f:eq=r[10]==0
  elif w==0xb100055f:eq=S(r[10])==-1
  elif w==0xeb0903eb:
   x=-S(r[9]);v=not -2**63<=x<2**63;r[11]=x&MASK
  elif w==0x9aca0d2b:
   a,b=S(r[9]),S(r[10]);r[11]=(0 if b==0 else (-1 if (a<0)!=(b<0) else 1)*(abs(a)//abs(b)))&MASK
  elif w==0x9b0aa569:r[9]=(r[9]-r[11]*r[10])&MASK
  elif w==0xeb0a013f:eq=S(r[9])==S(r[10]);lt=S(r[9])<S(r[10])
  elif w==0xf100013f:eq=r[9]==0;lt=S(r[9])<0
  elif w in (0x9a9f17e9,0x9a9f07e9,0x9a9fa7e9,0x9a9fc7e9,0x9a9fd7e9,0x9a9fb7e9):
   r[9]=int({0x9a9f17e9:eq,0x9a9f07e9:not eq,0x9a9fa7e9:lt,0x9a9fc7e9:lt or eq,0x9a9fd7e9:not(lt or eq),0x9a9fb7e9:not lt}[w])
  elif w&0xff000010==0x54000000:
   cond=w&15; off=(w>>5)&0x7ffff;off=off-0x80000 if off&0x40000 else off
   if {0:eq,1:not eq,3:lo,7:not v}[cond]:pc=pc-1+off
  elif w&0xff00001f in (0xb4000009,0xb5000009):
   off=(w>>5)&0x7ffff;off=off-0x80000 if off&0x40000 else off
   if (r[9]==0)==(w&0xff00001f==0xb4000009):pc=pc-1+off
  elif w&0xfc000000==0x94000000:
   off=w&0x3ffffff;off=off-0x4000000 if off&0x2000000 else off;r[30]=pc;pc=pc-1+off
  elif w&0xfc000000==0x14000000:
   off=w&0x3ffffff;off=off-0x4000000 if off&0x2000000 else off;pc=pc-1+off
  elif w==0xd4200000:return 'trap'
  elif w==0xaa0b03e9:r[9]=r[11]
  elif w==0xaa0903e0:r[0]=r[9]
  elif w==0xd65f03c0:
   if r[30]==MASK:
    assert sp==0x1000000 and r[29]==0;return S(r[0])
   pc=r[30]
  else:raise Exception(hex(w))
 raise Exception('no return')
rng=random.Random(19); vals=[-2**63,-2**63+1,-1,0,1,2**63-1,2**53+1,2**32,2**32-1]
cases=[(a,b,op) for a,b in zip(vals,vals[::-1]) for op in ['+','-','*']]+[(rng.randint(-2**40,2**40),rng.randint(-2**40,2**40),rng.choice(['+','-','*'])) for _ in range(30)]
with tempfile.TemporaryDirectory() as d:
 d=pathlib.Path(d)
 for a,b,op in cases:
  (d/'native-input.nex').write_text(f'fn main() {{let a=i64("{a}");let b=i64("{b}");return a{op}b;}}')
  subprocess.run([exe,'run',backend],cwd=d,check=True,stdout=subprocess.DEVNULL)
  exp=eval(f'({a}){op}({b})');exp=exp if -2**63<=exp<2**63 else 'trap';res=simulate((d/'native.o').read_bytes());assert exp==res,(a,b,op,exp,res)
print(f'PASS {len(cases)} ARM64 instruction simulation cases (not hardware)')
# Exact truncation and remainder, including INT64_MIN % -1.
with tempfile.TemporaryDirectory() as d:
 d=pathlib.Path(d)
 def run(src):
  (d/'native-input.nex').write_text(src)
  subprocess.run([exe,'run',backend],cwd=d,check=True,stdout=subprocess.DEVNULL)
  return simulate((d/'native.o').read_bytes())
 count=0
 for a,b in [(a,b) for a in vals for b in vals]+[(rng.randint(-2**63,2**63-1),rng.randint(-2**63,2**63-1)) for _ in range(70)]:
  for op in ('/','%'):
   q=0 if b==0 else (-1 if (a<0)!=(b<0) else 1)*(abs(a)//abs(b))
   expect='trap' if b==0 or (op=='/' and q==2**63) else q if op=='/' else a-q*b
   got=run(f'fn main() {{return i64("{a}"){op}i64("{b}");}}');assert got==expect,(a,b,op,got,expect);count+=1
 for a,b in [(a,b) for a in vals for b in vals]:
  for op in ('==','!=','<','<=','>','>='):
   got=run(f'fn main() {{if i64("{a}"){op}i64("{b}") {{return i64(1);}}else {{return i64(0);}}}}')
   assert got==int(eval(f'({a}){op}({b})')),(a,b,op,got);count+=1
 for n in [0,1,2,7,19,100,1000]:
  src=f'fn main() {{let n=i64({n});let s=i64(0);let i=i64(0);while i<n {{if i%i64(2)==i64(0) || i%i64(5)==i64(0) {{s=s+i*i;}}i=i+i64(1);}}return s;}}'
  got=run(src);assert got==sum(i*i for i in range(n) if i%2==0 or i%5==0),(n,got);count+=1
 for src,expect in [('fn main(){if i64(1)==i64(1) || i64(1)/i64(0)==i64(1){return i64(42);}return i64(0);}',42),('fn main(){if i64(1)==i64(2) && i64(1)/i64(0)==i64(1){return i64(0);}return i64(42);}',42),('fn main(){let a=i64(0);while a<i64(10){let b=i64(1);a=a+b;}return a;}',10),('fn main(){let a=i64(0);if 1 {a=i64(7);}else{a=i64(9);}return a;}',7)]:
  assert run(src)==expect;count+=1
 for src in ['fn main(){let a=i64(1);a=1;return a;}','fn main(){if i64(1){return i64(1);}return i64(0);}','fn main(){let a=i64(1);if 1 {a=0;}return a;}','fn main(){if 0 {return i64(1);}}','fn main(){return i64(9007199254740993);}']:
  (d/'native-input.nex').write_text(src)
  assert subprocess.run([exe,'run',backend],cwd=d,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0,src
 print(f'PASS {count} flow/comparison/division cases and 5 rejected programs')

# Native calls, nested evaluation, eight argument registers, and recursion.
with tempfile.TemporaryDirectory() as d:
 d=pathlib.Path(d)
 def run(src):
  (d/'native-input.nex').write_text(src)
  subprocess.run([exe,'run',backend],cwd=d,check=True,stdout=subprocess.DEVNULL)
  return simulate((d/'native.o').read_bytes())
 samples=[
 ('fn add(a,b){return a+b;} fn main(){return add(i64(19),i64(23));}',42),
 ('fn main(){return f(i64(21))+f(i64(7));} fn f(x){return x*i64(2);}',56),
 ('fn f(a,b,c,d,e,f,g,h){return a+b+c+d+e+f+g+h;} fn main(){return f(i64(1),i64(2),i64(3),i64(4),i64(5),i64(6),i64(7),i64(8));}',36),
 ('fn fact(n){if n<=i64(1){return i64(1);}return n*fact(n-i64(1));} fn main(){return fact(i64(20));}',2432902008176640000),
 ('fn fib(n){if n<=i64(1){return n;}return fib(n-i64(1))+fib(n-i64(2));} fn main(){return fib(i64(12));}',144),
 ('fn even(n){if n==i64(0){return i64(1);}return odd(n-i64(1));} fn odd(n){if n==i64(0){return i64(0);}return even(n-i64(1));} fn main(){return even(i64(99));}',0),
 ('fn f(x){return x*i64(2);} fn main(){return f(i64("9223372036854775807"));}','trap'),
 ('fn a(){return i64(42);} fn main(){a();return a();}',42),
 ('fn f(x){return x;} fn main(){return f(f(f(i64(-7))));}',-7)]
 for src,expect in samples:
  assert run(src)==expect,src
 for n in range(21):
  src=f'fn fact(n){{if n<=i64(1){{return i64(1);}}return n*fact(n-i64(1));}} fn main(){{return fact(i64({n}));}}'
  import math
  assert run(src)==math.factorial(n),n
 for src in ['fn f(x){return x;} fn main(){return f(1);}','fn f(x){return x==i64(1);} fn main(){return f(i64(1));}','fn f(a,b,c,d,e,f,g,h,i){return a;} fn main(){return i64(0);}','fn f(x){let y=x;} fn main(){return f(i64(1));}','fn main(){return print(i64(1));}']:
  (d/'native-input.nex').write_text(src)
  assert subprocess.run([exe,'run',backend],cwd=d,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0,src
 print('PASS 30 call/recursion cases and 5 rejected programs')

# Constant materialization and self-tail recursion are independently checked.
with tempfile.TemporaryDirectory() as d:
 d=pathlib.Path(d)
 def compile_src(src):
  (d/'native-input.nex').write_text(src)
  subprocess.run([exe,'run',backend],cwd=d,check=True,stdout=subprocess.DEVNULL)
  return (d/'native.o').read_bytes()
 for value in [0,1,65536,2**32,2**48,2**63-1,-1,-65536,-2**63]:
  data=compile_src(f'fn main(){{return i64("{value}");}}')
  assert simulate(data)==value
  n=struct.unpack_from('<Q',data,80)[0]//4
  words=struct.unpack_from('<'+'I'*n,data,312)
  loads=sum((w&0xff80001f) in (0xd2800009,0xf2800009) for w in words)
  expected=max(1,sum(bool((value&MASK)>>(16*i)&65535) for i in range(4)))
  assert loads==expected,(value,loads,expected)
 for value in [-1,-7,-65536,-9007199254740991]:
  assert simulate(compile_src(f'fn main(){{return i64({value});}}'))==value
 # A single initial call, followed by a self-tail loop in constant stack.
 src='fn sum(n,a){if n==i64(0){return a;}return sum(n-i64(1),a+n);} fn main(){return sum(i64(5000),i64(0));}'
 assert simulate(compile_src(src),max_stack=256)==12502500
 src='fn swap(n,a,b){if n==i64(0){return a;}return swap(n-i64(1),b,a);} fn main(){return swap(i64(5001),i64(17),i64(42));}'
 assert simulate(compile_src(src),max_stack=256)==42
 src='fn add(n,a){if n==i64(0){return a;}return add(n-i64(1),a+i64(1));} fn main(){return add(i64(2),i64("9223372036854775806"));}'
 assert simulate(compile_src(src),max_stack=256)=='trap'
 print('PASS 16 constant encoding, signed literal and tail-recursion cases')

# Local i64 lists: aliasing, exact integer contents, bounds and capacity.
with tempfile.TemporaryDirectory() as d:
 d=pathlib.Path(d)
 def compile_list(src):
  (d/'native-input.nex').write_text(src)
  return subprocess.run([exe,'run',backend],cwd=d,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 def run_list(src):
  assert compile_list(src).returncode==0,src
  return simulate((d/'native.o').read_bytes())
 cases=[
 ('fn main(){let a=list();return i64(len(a));}',0),
 ('fn main(){let a=list();push(a,i64(19));push(a,i64(23));return a[i64(0)]+pop(a);}',42),
 ('fn main(){let a=list();let b=a;push(b,i64(7));a[i64(0)]=i64(42);return pop(b);}',42),
 ('fn main(){let a=list();let b=list();push(a,i64(7));push(b,i64(42));return pop(b)-pop(a);}',35),
 ('fn main(){let a=list();push(a,i64("9223372036854775807"));return pop(a);}',2**63-1),
 ('fn main(){let a=list();return pop(a);}','trap'),
 ('fn main(){let a=list();push(a,i64(1));return a[i64(-1)];}','trap'),
 ('fn main(){let a=list();push(a,i64(1));a[i64(1)]=i64(3);return i64(0);}','trap'),
 ('fn main(){let a=list();let i=i64(0);while i<i64(33){push(a,i);i=i+i64(1);}return i64(0);}','trap'),
 ('fn f(n){let a=list();push(a,n);if n==i64(0){return pop(a);}return f(n-i64(1))+pop(a);} fn main(){return f(i64(6));}',21),
 ('fn f(n){let a=list();push(a,n);if n==i64(0){return i64(len(a));}return f(n-i64(1));} fn main(){return f(i64(100));}',1)]
 for src,expected in cases: assert run_list(src)==expected,src
 for n in range(33):
  src=f'fn main(){{let a=list();let i=i64(0);while i<i64({n}){{push(a,i);i=i+i64(1);}}let s=i64(0);while i64(len(a))>i64(0){{s=s+pop(a);}}return s;}}'
  assert run_list(src)==n*(n-1)//2,n
 rejected=['fn main(){let a=list();return a;}','fn f(x){return x;} fn main(){let a=list();return f(a);}','fn main(){let a=list();push(a,1);return i64(0);}','fn main(){let i=i64(0);while i<i64(2){let a=list();i=i+i64(1);}return i;}', 'fn main(){let a=list();let x=push(a,i64(1));return i64(0);}', 'fn main(){let a=list();return a[0];}']
 for src in rejected: assert compile_list(src).returncode!=0,src
 print('PASS 44 local-list cases and 6 rejected programs')

# Native string values use bytes, not Unicode code points. Reference oracle:
# Python UTF-8 encoding; no generated machine code is trusted as the oracle.
with tempfile.TemporaryDirectory() as d:
 d=pathlib.Path(d)
 def compile_string(src):
  (d/'native-input.nex').write_text(src)
  return subprocess.run([exe,'run',backend],cwd=d,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 def run_string(src):
  assert compile_string(src).returncode==0,src
  return simulate((d/'native.o').read_bytes())
 import json
 samples=["", "NEX", "mañana", "λ", "a\0b", "\n\t", "é"*32]
 total=0
 for s in samples:
  literal=json.dumps(s,ensure_ascii=False).replace("\\u0000","\\x00")
  raw=s.encode("utf-8")
  assert run_string(f'fn main(){{let s={literal};return i64(len(s));}}')==len(raw);total+=1
  for i,v in enumerate(raw):
   assert run_string(f'fn main(){{let s={literal};return i64(s[i64({i})]);}}')==v;total+=1
 for src,expected in [
  ('fn main(){let s="NEX";let t=s;return i64(t[i64(1)]);}',69),
  ('fn main(){let a="a";let b="b";return i64(a[i64(0)])+i64(b[i64(0)]);}',195),
  ('fn main(){let i=i64(0);let n=i64(0);while i<i64(3){let a="NEX";n=n+i64(a[i]);i=i+i64(1);}return n;}',235),
  ('fn main(){let s="";return i64(s[i64(0)]);}','trap'),
  ('fn main(){let s="NEX";return i64(s[i64(-1)]);}','trap'),
  ('fn main(){let s="NEX";return i64(s[i64(3)]);}','trap')]:
  assert run_string(src)==expected,src;total+=1
 for src in ['fn main(){let s="NEX";s[i64(0)]=i64(0);return i64(0);}','fn main(){return "NEX";}','fn f(x){return x;} fn main(){return f("NEX");}','fn main(){let s="NEX";return s[i64(0)];}']:
  assert compile_string(src).returncode!=0,src
 print(f'PASS {total} byte-string cases and 4 rejected programs')
