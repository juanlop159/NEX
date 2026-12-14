"""Tiny layered motion fixture, explicitly separate from the smooth #115 clips."""
def moving_clips(conditions,frames=3,w=4,h=4):
    rgb=[]
    for a,b in conditions:
        for f in range(frames):
            t=2*f/(frames-1)-1 if frames>1 else 0
            cx=.5+.28*a*t;cy=.52+.13*b*t
            for y in range(h):
                for x in range(w):
                    # Deterministic 4x4 supersampling for edges, not a learned renderer.
                    total=[0.,0.,0.]
                    for sy in range(4):
                        for sx in range(4):
                            u=(x+(sx+.5)/4)/w;v=(y+(sy+.5)/4)/h
                            c=[.17+.08*u,.25+.1*v,.36+.06*u*v]
                            if (u-cx)**2+(v-cy)**2<.25**2:c=[.78,.38+.14*b,.18+.10*a]
                            # Fixed foreground stripe occludes the moving object.
                            if .45<=u<=.56 and .15<=v<=.85:c=[.28,.65,.62]
                            for k in range(3):total[k]+=c[k]
                    rgb.extend(int(255*min(1,max(0,q/16))+.5) for q in total)
    return dict(schema='nex-latent-clips/1',clips=len(conditions),frames=frames,width=w,height=h,
                conditions_q1000=[round(1000*x) for pair in conditions for x in pair],rgb8=rgb)

def splits():
    return moving_clips([(-1,-1),(-1,1),(1,-1),(1,1)]),moving_clips([(-.5,.5),(.5,-.5)]),moving_clips([(-.75,.25),(.25,-.75)])
