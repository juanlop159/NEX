"""Resolve generated facial landmarks into NEX pixel locks. Single frontal face only."""
import math

KEYS = ('leftEye', 'rightEye', 'nose', 'outerLips')


def geometry(frame, width, height):
    faces = frame.get('faces')
    if type(faces) is not list or len(faces) != 1 or type(faces[0]) is not dict:
        raise ValueError('feature lock requires exactly one face')
    parts = []
    for key in KEYS:
        points = faces[0].get(key)
        if type(points) is not list or not 3 <= len(points) <= 128:
            raise ValueError('missing or incomplete '+key)
        if not all(type(p) is list and len(p)==2 and
                   all(type(v) in (int,float) and 0<=v<=1 for v in p) for p in points):
            raise ValueError('invalid '+key)
        part = [(x*width,y*height) for x,y in points]
        if any(max(axis)-min(axis)<1 for axis in zip(*part)):
            raise ValueError('degenerate '+key)
        parts.append(part)
    centers = [tuple(sum(axis)/len(axis) for axis in zip(*part)) for part in parts]
    left,right,nose,mouth = centers
    span = math.dist(left,right)
    mid = [(a+b)/2 for a,b in zip(left,right)]
    if (span < 16 or abs(left[1]-right[1]) > .5*span or
            not mid[1] < nose[1] < mouth[1] or
            max(abs(nose[0]-mid[0]), abs(mouth[0]-mid[0])) > .7*span or
            not .45*span <= mouth[1]-mid[1] <= 2*span):
        raise ValueError('small, tilted or ambiguous face')
    return parts, span


def resolve(frame, width, height):
    parts, span = geometry(frame,width,height)
    rects = []
    for i,part in enumerate(parts):
        x,y = zip(*part)
        margin = max(3,math.ceil(.13*span))
        # Include brows with the eyes. Use half-open integer bounds.
        top = math.floor(min(y))-(math.ceil(.43*span) if i<2 else margin)
        left = math.floor(min(x))-margin
        right = math.floor(max(x))+margin+1
        bottom = math.floor(max(y))+margin+1
        if min(top,left)<0 or right>width or bottom>height:
            raise ValueError('face too close to edge')
        rects.append([left,top,right-left,bottom-top])
    return rects


def drift(before, after, width, height):
    """Landmark displacement divided by original eye spacing. No identity inference."""
    source, span = geometry(before,width,height)
    candidate, _ = geometry(after,width,height)
    distances = []
    for a,b in zip(source,candidate):
        if len(a)!=len(b):
            raise ValueError('incompatible landmark sets')
        distances.extend(math.dist(x,y) for x,y in zip(a,b))
    return sum(distances)/len(distances)/span
