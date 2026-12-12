"""Independent scalar oracle for the synthetic learned-image experiment.
Only standard-library Python, tests only; NEX runtime does not import it.
Run after the NEX example: python3 tests/image_foundation_check.py image-lab.txt image-lab.png
"""
import math
import pathlib
import struct
import sys

MOD = 2147483647
N = 8
SCHEDULE = (.04, .2, .5, .85, 1.)

def noise(count, seed):
    result = []
    for _ in range(0, count, 2):
        seed = seed * 16807 % MOD
        u = seed / MOD
        seed = seed * 16807 % MOD
        v = seed / MOD
        radius = math.sqrt(-2 * math.log(u))
        result.extend((radius * math.cos(math.tau * v), radius * math.sin(math.tau * v)))
    return result[:count]

def target(kind, sample):
    amplitude = .65 + .35 * ((sample * 7) % 19) / 18
    if sample >= 100:
        amplitude = .65 + .35 * (((sample * 7) % 19) + .37) / 19
    return [amplitude if abs(x-y if kind == 0 else x+y-N+1) <= 1 else -amplitude
            for y in range(N) for x in range(N)]

def model(kind):
    result = []
    clean = [target(kind, s) for s in range(24)]
    for step, alpha in enumerate(SCHEDULE[:-1]):
        eps = noise(24 * N * N, 9001 + kind * 503 + step * 973)
        coefs = []
        for p in range(N * N):
            y = [row[p] for row in clean]
            x = [math.sqrt(alpha)*v + math.sqrt(1-alpha)*eps[s*N*N+p]
                 for s, v in enumerate(y)]
            # Solve the two-variable normal equation using uncentred raw sums.
            sx, sy = math.fsum(x), math.fsum(y)
            sxx = math.fsum(v*v for v in x) + .25
            sxy = math.fsum(u*v for u, v in zip(x, y))
            slope = (24*sxy-sx*sy)/(24*sxx-sx*sx)
            coefs.append((slope, (sy-slope*sx)/24))
        result.append(coefs)
    return result

def sample(weights, seed):
    x = noise(N*N, seed)
    for coeffs, a, z in zip(weights, SCHEDULE, SCHEDULE[1:]):
        # Algebraically expanded DDIM expression.
        scale = math.sqrt((1-z)/(1-a))
        pred = [max(-1, min(1, w*v+b)) for (w,b),v in zip(coeffs,x)]
        x = [scale*v + (math.sqrt(z)-scale*math.sqrt(a))*p for v,p in zip(x,pred)]
    return x

def mse(x,y):
    return math.fsum((a-b)**2 for a,b in zip(x,y))/len(x)

def expected():
    models = [model(k) for k in range(2)]
    good = [[], []]
    wrong = []
    for i in range(8):
        for k in range(2):
            out = sample(models[k], 44001+i*97)
            good[k].append(mse(out,target(k,101+i)))
            wrong.append(mse(out,target(1-k,101+i)))
    return [math.fsum(g)/len(g) for g in (*good, wrong)]

def main():
    lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
    actual = [float(lines[lines.index(label)+1]) for label in
              ("held-out class 0 MSE", "held-out class 1 MSE", "wrong-class MSE")]
    for a, b in zip(actual, expected()):
        if not math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8):
            raise SystemExit(f"image oracle mismatch: {a} vs {b}")
    png = pathlib.Path(sys.argv[2]).read_bytes()
    if png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR" or struct.unpack(">II",png[16:24]) != (256,128):
        raise SystemExit("image lab PNG signature/dimensions mismatch")
    print("PASS independent scalar image oracle and PNG dimensions", actual)

if __name__ == "__main__":
    main()
