"""No-weight prompt boundary and protocol checks. No fake inference."""
import pathlib,tempfile
from sd15_prompt_input import parse_ids,prompt_bytes,pinned_bytes
def refused(fn):
    try: fn()
    except AssertionError: return
    raise AssertionError("invalid input accepted")
def main():
    if not __debug__: raise SystemExit("assertions must be enabled")
    pos=[49406,3306]+[49407]*75; neg=[49406]+[49407]*76
    def wire(ids): return "\n".join(map(str,ids))+"\n"
    assert parse_ids(wire(pos+neg))==(pos,neg)
    for bad in (pos+neg[:-1],pos+neg+[0],[0]+pos[1:]+neg,
                pos[:-1]+[49408]+neg,pos[:-1]+[1]+neg,
                pos[:1]+[49406]+pos[2:]+neg):
        refused(lambda:parse_ids(wire(bad)))
    refused(lambda:parse_ids(wire(pos+neg).replace("3306","3.306e3")))
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)/"prompt"
        for ok in (b"",b"A man under rain.\n",b"a"*256):
            p.write_bytes(ok); assert prompt_bytes(p)==ok
        for bad in (b"a"*257,b"\xff",b"\x00",b"<tag>",b"&amp;"):
            p.write_bytes(bad); refused(lambda:prompt_bytes(p))
        p.write_bytes(b"wrong"); refused(lambda:pinned_bytes(p,"vocab.json",2097152))
    print("PASS Creator prompt input boundaries: two 77-token contexts, 13 refusals")
if __name__=="__main__": main()
