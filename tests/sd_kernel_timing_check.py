"""Timing header is metadata, never part of the exact numeric hash."""
from sd15_kernel_ab import parse_output
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    raw="0.125\n-0.25\nPASS SD original weight kernel\n"
    assert parse_output(raw,False)==(raw,[.125,-.25],None)
    assert parse_output("NEX-KERNEL-SECONDS/1\n1.25e-3\n"+raw,True)==(raw,[.125,-.25],.00125)
    for bad in ("NEX-KERNEL-SECONDS/1\n0\n","NEX-KERNEL-SECONDS/1\nnan\n","WRONG\n1\n"):
        try: parse_output(bad+raw,True)
        except AssertionError: pass
        else: raise AssertionError("invalid timing accepted")
    print("PASS SD kernel timing protocol: two valid and three invalid cases")
if __name__=="__main__": main()
