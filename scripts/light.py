import math
from functools import lru_cache

import numpy as np
from field import (
    CFG,
    GLYPHS,
    TAU,
    R,
    bounds,
    ease,
    gaussian,
    grid,
    orbit,
    pin,
    resample,
    screen,
    stamp,
)


def grade(f, k):
    x, y = grid(k)
    u, v = screen(x, y)
    b = np.hypot(u, v)
    arc = gaussian(b, 108.0, 42.0) * ease(24.0, 86.0, v)
    shoulder = gaussian(u, -130, 52) * gaussian(v, 0, 87)
    approach = gaussian(u, -129.0, 91) * gaussian(v, 5.0, 56.0)
    f[0] *= 1.0 - 0.24 * approach
    f[1] *= (0.54 - 0.33 * arc) * (1.0 - 0.21 * shoulder) + 0.24 * approach
    f[2] *= (0.75 - 0.46 * arc) * (1.0 - 0.37 * shoulder)
    f[0] *= 0.89
    for layer in f:
        layer *= 0.49 + 0.55 * ease(0.04, 0.61, layer)
    f[1] += (
        gaussian(b, R + 0.72, 1.0)
        * (0.48 + 0.35 * np.cos(np.arctan2(v, u) + 2.41))
        * (1.0 - ease(9.0, 18.0, v) * ease(82.0, 14.0, v))
    )
    f[2] += (
        gaussian(b, R + 0.35, 0.36)
        * 0.83
        * (1.0 - ease(10.0, 20.0, v) * ease(80.0, 18.0, v))
    )
    flare(f, k, 639.0, 280.0, 1.12, 1.33)
    flare(f, k, 724.0, 126.3, 0.67, 0.94)
    flare(f, k, 859.0, 310.6, 0.35, 0.69)
    return f


def flare(f, k, x, y, amount, size):
    x *= k
    y *= k
    for channel, r, ratio, power in [
        (1, 23, 1, 0.113),
        (1, 10, 1, 0.23),
        (2, 4, 1, 0.69),
        (2, 1.2, 1, 1.86),
        (1, 0.54, 125, 0.285),
        (2, 0.51, 32, 0.83),
        (2, 9, 0.075, 0.62),
    ]:
        pin(f[channel], x, y, r * size * k, power * amount, ratio)


@lru_cache
def orbits():
    paths = []
    rng = np.random.default_rng(CFG["seed"] + 11)
    angles = np.linspace(0.0, TAU, 8193)
    for radius, size, layer, reps, energy in [
        (109, 8, 2, 1, 0.69),
        (116, 8, 1, 2, 1.03),
        (127, 10, 2, 1, 1.36),
        (145, 11, 2, 2, 1.54),
        (161, 12, 0, 2, 1.55),
        (188, 13, 1, 3, 1.46),
        (211, 12, 0, 3, 1.61),
        (242, 14, 0, 4, 1.44),
        (277, 13, 1, 4, 1.04),
        (308, 14, 0, 5, 0.91),
        (342, 14, 0, 6, 0.53),
    ]:
        xx, yy = orbit(radius, angles, radius < 120.0)
        lengths = resample(xx, yy)
        n = int(lengths[-1] / (reps * size * 0.96))
        s = (np.arange(n) + rng.uniform(0, 0.17, n)) / n
        group = 1 if reps > 1 else 2
        power = ease(0.02, 0.69, np.cos(TAU * (s * group + rng.random())))
        power = power * rng.uniform(0.44, 1.35, n) * energy
        chars = rng.choice(list(GLYPHS), n)
        active = power > 0.035
        p = np.concatenate([(s[active] + j) / reps for j in range(reps)])
        glyphs = np.tile(chars[active], reps)
        val = np.tile(power[active], reps)
        paths.append(
            [
                radius,
                size,
                layer,
                reps,
                xx,
                yy,
                0.91 * lengths / lengths[-1] + 0.09 * angles / TAU,
                p,
                glyphs,
                val,
            ]
        )
    return paths


def currents(f, k, t):
    for r, size, layer, reps, xx, yy, param, p, chars, val in orbits():
        g = (p - t / reps) % 1.0
        xs = np.interp(g, param, xx)
        ys = np.interp(g, param, yy)
        u, v = screen(xs, ys)
        flux = val * bounds(xs, ys) * (1.0 - 0.24 * u / r)
        if r < 120:
            flux *= 1.0 - ease(11.0, 20, v) * ease(84.0, 27.0, v)
        for x, y, ch, powr in zip(xs, ys, chars, flux):
            stamp(f[layer], x * k, y * k, ch, size * k, powr)


@lru_cache
def raypath(radius):
    a = np.linspace(0, TAU, 8193)
    x, y = orbit(radius, a, radius == R)
    lengths = resample(x, y)
    return lengths / lengths[-1], x, y


def beams(f, k, t):
    for i, (r, strength, phase) in enumerate(
        [
            (R, 0.98, 0.71),
            (R, 0.54, 0.211),
            (123.0, 1.53, 0.938),
            (151.0, 0.83, 0.538),
            (210.0, 0.49, 0.382),
        ]
    ):
        pos, x, y = raypath(r)
        p = (phase - t + np.arange(0, 122) / 2100.0) % 1.0
        xx, yy = np.interp(p, pos, x), np.interp(p, pos, y)
        z = (1.0 - np.arange(len(p)) / len(p)) ** 2 * strength
        if r == R:
            _, v = screen(xx, yy)
            z *= 1.0 - ease(9.0, 20.0, v) * ease(75.0, 32.0, v)
        for j, (tx, ty, a) in enumerate(zip(xx, yy, z)):
            if a < 0.05:
                break
            pin(f[2], tx * k, ty * k, k * 0.77, a * 0.42)
            if j % 5 == 0:
                pin(f[1], tx * k, ty * k, k * 3.8, a * 0.21)
        pulse = (0.45 + 0.28 * math.sin(TAU * (2 * t + 0.21 * i)) ** 2) * z[0]
        flare(f, k, xx[0], yy[0], pulse, 0.73 if i < 3 else 0.38)
    amp = (0.5 + 0.5 * np.cos((2 * t - 0.396) * TAU)) ** 4
    flare(f, k, 639.0, 280.0, 0.15 + 0.93 * amp, 1.01)
    for j, (x, y) in enumerate(
        [
            (522, 122),
            (1075, 338),
            (894, 415),
            (598, 54),
            (469, 377),
            (999, 82),
            (570, 415),
        ]
    ):
        pulse = (0.5 + 0.5 * np.cos(TAU * (t * (j % 3 + 1) + 0.314 * j))) ** 10
        pin(f[0], x * k, y * k, 0.45 * k, 0.93 * pulse, 9.2)
        pin(f[0], x * k, y * k, 4.6 * k, 0.72 * pulse, 0.083)
        pin(f[0], x * k, y * k, 2.1 * k, 0.32 * pulse)
