"""Independent direct square-neighborhood mask reference."""
def combine(a,b,mode):
    return [int((x or y) if mode==0 else (x and y) if mode==1 else (x and not y)) for x,y in zip(a,b)]
def morph(a,w,h,r,dilate):
    out=[]
    for y in range(h):
        for x in range(w):
            neighbors=[a[yy*w+xx] if 0<=xx<w and 0<=yy<h else 0 for yy in range(y-r,y+r+1) for xx in range(x-r,x+r+1)]
            out.append(int(any(neighbors) if dilate else all(neighbors)))
    return out
