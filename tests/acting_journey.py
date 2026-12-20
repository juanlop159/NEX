"""Exercise the NEX editor on two clocks and on deliberately invalid performances."""
import argparse
import json
from pathlib import Path

from acting_movie import ROOT
from journey import edit
from performance import compile_take


def check(exe):
    good=bad=0
    for mode in ('run','interpret'):
        def accept(beats,row,want):
            nonlocal good
            assert edit(exe,beats,row,len(want),mode)==want
            good+=1

        def refuse(beats,row,count):
            nonlocal bad
            try:
                edit(exe,beats,row,count,mode)
            except ValueError:
                bad+=1
                return
            raise AssertionError('accepted invalid schedule')

        beats=[20,73,137]
        a=[0.]*160
        a[38:41]=[.86,1.,.88]
        a[88]=1.
        a[125:127]=[.86,.86]
        accept(beats,a,[39,125])
        accept(beats,a,[125])
        # Shift each moment independently, then move the musical boundary.
        a[54:57]=[.87,.94,1.]
        accept(beats,a,[56,125])
        accept([20,98,137],a,[88,125])
        for b in ([0.,1.], [2,2,88],[9,43,160],[9,44.5,130]):
            refuse(b,a,2 if len(b)>2 else 1)
        refuse(beats,a,3)
        refuse(beats,a[:-1],1)
        refuse(beats,[.859]*160,2)
        refuse(beats,[0.]*72+[1.]*88,2)
        refuse(beats,[1.01]+a[1:],1)
        refuse(beats,a[:-1]+[-.01],2)
        for line in ('der17 alerta izq15 dudax2 frente sonrie cuerdas largo gesto',
                     'izq17 alerta der15 dudax2 frente sonrie cuerdas largo gesto'):
            plan,_,controls,_,_=compile_take(exe,line,1,5957,False)
            accept(plan['beats'],controls[:-1,8].tolist(),[77,225])
    print(json.dumps(dict(accepted=good,rejected=bad,engines=2)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('nex',type=Path)
    check(parser.parse_args().nex.resolve())
