import struct,subprocess,tempfile,pathlib,random
root=pathlib.Path(__file__).resolve().parents[1]; exe=root/"bin/nex-linux-amd64"; backend=root/"core/native.nex"
MASK=2**64-1
S=lambda x:(x+2**63)%2**64-2**63
# Independent small instruction interpreter, not physical ARM execution.
def simulate(data):
 n=struct.unpack_from('<Q',data,80)[0] # LC_SEGMENT_64 filesize
 assert n%4==0
 words=struct.unpack_from('<'+'I'*(n//4),data,312)
 r=[0]*32; mem={}; sp=0x10000; v=eq=False; pc=0
 while pc<len(words):
  w=words[pc];pc+=1
  if w&0xffc003ff==0xd10003ff: sp-=(w>>10)&4095
  elif w&0xffc003ff==0x910003ff: sp+=(w>>10)&4095
  elif w&0xff80001f==0xd2800009: r[9]=((w>>5)&65535)<<(((w>>21)&3)*16)
  elif w&0xff80001f==0xf2800009:
   shift=((w>>21)&3)*16;r[9]=(r[9]&~(65535<<shift))|(((w>>5)&65535)<<shift)
  elif w&0xffc003e0==0xf90003e0:mem[sp+8*((w>>10)&4095)]=r[w&31]
  elif w&0xffc003e0==0xf94003e0:r[w&31]=mem[sp+8*((w>>10)&4095)]
  elif w in (0xab0a0129,0xeb0a0129,0xeb0903e9):
   x=S(r[9])+S(r[10]) if w==0xab0a0129 else S(r[9])-S(r[10]) if w==0xeb0a0129 else -S(r[9]);v=not -2**63<=x<2**63;r[9]=x&MASK
  elif w==0x9b0a7d2b:r[11]=(S(r[9])*S(r[10]))&MASK
  elif w==0x9b4a7d2c:r[12]=((S(r[9])*S(r[10]))>>64)&MASK
  elif w==0xeb8bfd9f:eq=S(r[12])==(S(r[11])>>63)
  elif w==0x54000047:
   if not v:pc+=1
  elif w==0x54000040:
   if eq:pc+=1
  elif w==0xd4200000:return 'trap'
  elif w==0xaa0b03e9:r[9]=r[11]
  elif w==0xaa0903e0:r[0]=r[9]
  elif w==0xd65f03c0:
   assert sp==0x10000;return S(r[0])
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
