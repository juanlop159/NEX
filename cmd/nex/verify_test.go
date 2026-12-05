package main

import "testing"

func TestStackVerification(t *testing.T) {
	inst := func(op, a int) Instr { return Instr{Op: op, A: a} }
	tests := []struct {
		name  string
		code  []Instr
		valid bool
	}{
		{"return", []Instr{inst(Num, 0), inst(Ret, 0)}, true},
		{"balanced branch", []Instr{inst(Num, 0), inst(Jz, 4), inst(Num, 0), inst(Jmp, 5), inst(Num, 0), inst(Ret, 0)}, true},
		{"unreachable underflow", []Instr{inst(Num, 0), inst(Ret, 0), inst(Pop, 0)}, true},
		{"empty", nil, false},
		{"underflow", []Instr{inst(Pop, 0), inst(Num, 0), inst(Ret, 0)}, false},
		{"return empty", []Instr{inst(Ret, 0)}, false},
		{"return extra", []Instr{inst(Num, 0), inst(Num, 0), inst(Ret, 0)}, false},
		{"fallthrough", []Instr{inst(Num, 0)}, false},
		{"join mismatch", []Instr{inst(Num, 0), inst(Jz, 4), inst(Num, 0), inst(Jmp, 4), inst(Num, 0), inst(Ret, 0)}, false},
		{"loop stack growth", []Instr{inst(Num, 0), inst(Jmp, 0)}, false},
		{"store underflow", []Instr{inst(Num, 0), inst(Num, 0), inst(Store, 0), inst(Num, 0), inst(Ret, 0)}, false},
		{"call underflow", []Instr{inst(Call, 2), inst(Ret, 0)}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ok := func() (ok bool) {
				defer func() {
					if recover() != nil {
						ok = false
					}
				}()
				verifyStack(&Fn{Name: "test", Code: tt.code})
				return true
			}()
			if ok != tt.valid {
				t.Fatalf("accepted=%v expected=%v", ok, tt.valid)
			}
		})
	}
}
