"""Offline, independent image measurements for the controlled Iris grammar."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from film_test_io import read

kit = Path(sys.argv[1]).resolve()
es = ("Crea un vídeo macro de un iris turquesa con fibras doradas, reflejo de una ventana "
      "a la derecha, luz natural, acercamiento suave, la pupila se contrae, dos segundos y sonido sincronizado.")
en = ("Create a macro video of a teal iris with golden fibers, window reflection on the right, "
      "natural light, slow push in, the pupil contracts, two seconds and synchronized sound.")


def run(prompt, mode="plan", reject=False):
    p = subprocess.run(["sh", "direct.sh", mode, "320", "731", prompt],
                       cwd=kit, capture_output=True, text=True, timeout=120)
    if reject:
        assert p.returncode and 'brief:' in p.stderr, (prompt, p.stderr)
        assert not p.stdout
        return
    assert p.returncode==0, p.stderr
    info=json.loads(p.stdout)
    path=kit/info["job"]
    assert (path/"prompt.txt").read_text()==prompt
    assert json.loads((path/"plan.json").read_text())==info["plan"]
    if mode=="plan":
        assert not list(path.glob("*.png"))
        return info["plan"]
    return path


def p75(rgb):
    luma=sorted((54*r+183*g+19*b+128)//256
                for r,g,b in zip(rgb[::3],rgb[1::3],rgb[2::3]))
    return luma[3*len(luma)//4-1]


def verify(job, target):
    raw=read(job/"before.png",320,180)
    final=read(job/"frame_000.png",320,180)
    meter=json.loads((job/"meter.json").read_text())
    assert meter["p75_before"]==p75(raw)
    assert meter["p75_after"]==p75(final)
    assert abs(p75(final)-target)<=3
    if abs(p75(raw)-target)>3:
        assert 1<=meter["iterations"]<=4
        assert abs(p75(final)-target)<abs(p75(raw)-target)
    else:
        assert meter["iterations"]==0 and raw==final
    print(target,p75(raw),p75(final),hashlib.sha256(final).hexdigest())
    return raw,final


def measure(rgb):
    def pixel(x,y):
        i=3*(y*320+x)
        return rgb[i:i+3]
    radius=statistics.median(next(x for x in range(115) if sum(pixel(160+x,y))>72)
                             for y in range(84,96))
    def glints(side):
        return sum(min(pixel(160+side*x,y))>110 for x in range(20,82) for y in range(27,71))
    return radius,glints(1)-glints(-1)


assert run(es)==run(en)==dict(scene="iris",width=320,seed=731,frames=48,target_p75=90,
                              palette="teal",window="right",motion="contract",camera="push")
assert run("Foto macro de un iris ÁMBAR")["palette"]=="amber"
for extra in ["sin reflejo", "blue", "no teal", "y ámbar", "cámara fija",
              "la pupila se dilata", "luz tenue", "a dragon", "three seconds",
              "window reflection on the left", "$(id)", "x"*513]:
    run(es+" "+extra,reject=True)
for bad in ["", "iris", "video amber", "photo teal iris slow push in", "image amber iris two seconds"]:
    run(bad,reject=True)

video=run(es,"render")
verify(video,90)
frames=sorted(video.glob("frame_*.png"))
assert len(frames)==48
for i,path in enumerate(frames):
    radius,side=measure(read(path,320,180))
    t=i/47
    expected=(58-11.5*(1-math.cos(math.tau*i/48)))*(1+0.18*t*t*(3-2*t))
    assert abs(radius-expected)<=4 and side>125, (i,radius,expected,side)
print("AVI",hashlib.sha256((video/"scene.avi").read_bytes()).hexdigest())
left=run("Foto macro de iris turquesa, ventana a la izquierda, luz natural","render")
_,still=verify(left,90)
assert measure(still)[1]<-125
assert not (left/"scene.avi").exists()
dim=run("Photo of amber iris with dim light","render")
bright=run("Imagen de iris ámbar con luz intensa","render")
raw1,low=verify(dim,62)
raw2,high=verify(bright,122)
assert raw1==raw2 and p75(high)>p75(low)
assert sum(high[::3])>sum(high[2::3])
print("PASS bilingual plans, rejected constraints, pupil, reflection, metering and camera")
