"""A pair of opposite camera positions in the same environment."""
from wide import DEFAULT
from worker import require

STATION = 'rainy Tokyo railway platform, amber lamps, cool blue shadows, wet ground, night'
QUAY = 'ferry terminal at night, distant harbour lights, golden reflections on deep blue water'


def plate(actor,side,place=STATION,variant=0,cast=DEFAULT):
    require(type(place) is str and 2<=len(place.strip())<=90 and place.isascii() and place.isprintable(),
            'short English set')
    require(side in (-1,0,1) and type(variant) is int and 0<=variant<=5, 'camera or set variant')
    role = None
    if side:
        matches = [row for row in cast if row[0]==actor]
        require(len(matches)==1,'unknown or ambiguous actor')
        name,seed,text,blink,attempts = matches[0]
        role = dict(name=name,seed=seed,text=text,blink=blink,attempts=attempts,side=side,trim=name=='eli')
        prompt = 'distant defocused background, '+place+', soft bokeh, cinematic photograph, 85mm f1.4'
        negative = 'people, crowd, face, arms, hands, sharp foreground objects, white wall, daylight, monochrome, illustration, border, logo, watermark'
        seed += 741+173*variant
    else:
        subject = 'a glossy red passenger train, glowing headlights, tracks' if place==STATION else 'a single ferry boat with luminous cabin windows'
        prompt = 'night photograph, '+subject+', '+place+', cinematic color, wide shot, detailed'
        negative = 'cartoon, painting, daytime, monochrome, black and white, crowd, people, illustration, text, watermark, miniature, toy'
        seed = 6691+173*variant
    job = dict(width=768,height=512,steps=20,regions=[],prompt=prompt,negative=negative,seed=seed,guidance=5.5)
    return dict(job=job,role=role)
