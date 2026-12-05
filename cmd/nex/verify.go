package main

// verifyStack checks reachable control-flow stack heights. It does not prove
// value types, termination, resource limits or safety of host capabilities.
func verifyStack(f *Fn) {
	if len(f.Code) == 0 {
		fail("%s: empty bytecode", f.Name)
	}
	heights := make([]int, len(f.Code))
	for j := range heights {
		heights[j] = -1
	}
	heights[0] = 0
	work := []int{0}
	visit := func(pc, h int) {
		if pc < 0 || pc >= len(f.Code) {
			fail("%s: reachable fallthrough at %d", f.Name, pc)
		}
		if heights[pc] >= 0 {
			if heights[pc] != h {
				fail("%s: inconsistent stack height at %d", f.Name, pc)
			}
			return
		}
		heights[pc] = h
		work = append(work, pc)
	}
	for len(work) > 0 {
		pc := work[len(work)-1]
		work = work[:len(work)-1]
		i := f.Code[pc]
		h := heights[pc]
		need, delta := 0, 0
		switch i.Op {
		case Num, Str, Get:
			delta = 1
		case Set, Pop, Jz, Jnz:
			need, delta = 1, -1
		case Dup:
			need, delta = 1, 1
		case Neg, Not:
			need = 1
		case Add, Sub, Mul, Div, Mod, Eq, Ne, Lt, Le, Gt, Ge, Index:
			need, delta = 2, -1
		case Store:
			need, delta = 3, -3
		case Call:
			need, delta = i.A, 1-i.A
		case Ret:
			if h != 1 {
				fail("%s: return requires one stack value at %d", f.Name, pc)
			}
			continue
		case Jmp:
			visit(i.A, h)
			continue
		default:
			fail("%s: invalid opcode", f.Name)
		}
		if h < need {
			fail("%s: stack underflow at %d", f.Name, pc)
		}
		next := h + delta
		if i.Op == Jz || i.Op == Jnz {
			visit(i.A, next)
		}
		visit(pc+1, next)
	}
}
