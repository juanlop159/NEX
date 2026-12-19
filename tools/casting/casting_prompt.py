"""Short descriptions become a repeatable, centered actor job."""
def plain(text, seed):
    if not isinstance(text,str) or not text.isascii() or not text.isprintable() or not 2<=len(text.strip())<=98:
        raise ValueError('expected a short English subject description')
    if type(seed)!=int or not 1<=seed<=999999:
        raise ValueError('actor seed')
    return dict(width=512,height=512,steps=20,guidance=5.5,regions=[],seed=seed,
        prompt='centered closeup photo, '+text.strip()+', facing the camera, both eyes open, lips closed, head and shoulders, soft window light, detailed skin, cinematic 85mm color film',
        negative='child, cropped face, side view, glasses, teeth, open mouth, closed eyes, group, deformed eyes, heavy makeup, painting, illustration, plastic skin, text, logo')


def candidate(text, seed, attempt):
    job = plain(text, seed)
    if type(attempt)!=int or not 0<=attempt<=3:
        raise ValueError('attempt budget')
    if attempt:
        job['seed'] = seed + attempt*137
        job['prompt'] = ('front view of '+text.strip()+', center of frame, close up portrait photo, looking straight into the lens, direct eye contact, neutral expression, soft light, 85mm film')
        job['negative'] = ('child, side view, profile, looking away, hand, hat, glasses, multiple people, full body, cropped forehead, cropped chin, teeth, deformed eyes, closed eyes, anime, text, logo')
    if attempt>=2:
        job['prompt'] = ('color film still, '+text.strip()+', centered face portrait, eyes open staring directly at camera, upper torso visible, soft light, detailed skin, sharp focus')
        job['negative'] += ', monochrome, extreme closeup, cropped clothing, makeup, lipstick'
        job['guidance'] = 6.5
    return job
