"""Derive a blink, a wardrobe correction and a new location from a measured rig."""
from fit import silhouette
from worker import parse_job, require

PLACES = {
    'nai': "night street in Tokyo, rainy alley, red paper lanterns, bokeh",
    'luz': "old bookstore at night, amber tungsten lights, rows of books",
    'daro': "harbour at night, lighthouse, storm clouds",
}


def lids(rig, text, blink=1):
    job = dict(width=512, height=512, steps=18, seed=1431, guidance=4.4, regions=[],
        prompt='closeup portrait photo of '+text+', both eyes gently closed, long dark eyelashes resting, sleeping peacefully, relaxed face, detailed skin',
        negative='eyes open, looking at camera, visible irises, pupils, makeup, sunglasses, plastic skin, melted, blurry, group, watermark')
    if blink==2:
        job.update(seed=608, guidance=5.5,
                   prompt='eyes tightly closed, resting eyelids, sleeping, '+text+
                          ', closeup film photograph, eyelashes resting on cheeks, detailed skin')
    wide = blink in (3,4)
    if wide:
        job.update(seed=9317 if blink==3 else 176, guidance=7.,
                   prompt='close up film still of a sleeping adult with closed eyes, both eyes shut tight, dark curved eyelashes touching cheeks, peaceful deep sleep, photorealistic',
                   negative='open eyes, eyeballs, iris, pupils, gaze, looking at camera, wide awake, eye contact, eyeshadow, makeup, tears, drawing, painting, scars, text')
    parse_job(job)
    return dict(eyes=[[x, y, max(16, (1.56 if wide else 1.42)*r), max(14, (1.04 if wide else .87)*r)] for x,y,r,*_ in rig['eyes']],
                closed=job, peaks=[54,79,132])


def location(fitted, text, place, seed, preserve=False, setting=0):
    require(type(place) is str and place.isascii() and place.isprintable()
            and 2 <= len(place.strip()) <= 64, 'short English location needed')
    rig, coat = fitted['rig'], fitted['wardrobe']
    outline = silhouette(rig)
    fix = coat and not coat['matched'] and not preserve
    accent = ''
    if fix:
        # Allow the garment to regenerate. Hold the chin and hair.
        d = rig['eyes'][1][0]-rig['eyes'][0][0]
        m = rig['mouth'][1]
        x = sum(e[0] for e in rig['eyes'])/2
        cut = [[u,v] for u,v in outline if v <= m+.66*d]
        # Taper below the jaw. A horizontal boundary across the throat can
        # put the character on top of another neck.
        base = min(512, round(m+1.32*d, 2))
        throat = [[round(x+w*d, 2), base] for w in (-.50, .50)]
        mid = len(cut)//2
        outline = cut[:mid]+throat+cut[mid:] if base > cut[mid][1] else cut
        accent = coat['requested']+' jacket, '+coat['requested']+' fabric, '
    job = dict(width=512, height=512, steps=20, seed=seed, guidance=5.5, regions=[],
        prompt=accent+text+', '+place+', cinematic portrait, 85mm film',
        negative='crowd, multiple faces, text, daylight, washed out, watermark, painting, plastic skin, deformed')
    if setting:
        # A second take keeps the same identity but avoids prompting another
        # subject when we only need to fill the edges of an existing portrait.
        job['prompt'] = (('front view, '+coat['requested']+' denim jacket, dark cotton top, relaxed shoulders, ' if fix
                          else 'empty background, ')+place+', 85mm cinematic film photograph, bokeh')
        job['negative'] += ', raised arms, hands, fingers, elbows, person in background, bright light'
        job['seed'] += 41*setting
    parse_job(job)
    return dict(job=job, band=48 if fix else 32, outline=outline, shift=[0,0])
