import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "profile.json").read_text(encoding="utf-8"))
TAU = math.tau
W, H = 1120, 480
X, Y = 778.0, 246.0
R = 104.0
T = -0.260
C, S = math.cos(T), math.sin(T)
INCLINATION = 0.189
RS = 36.0
INNER = 121.0
GLYPHS = "0010110101001+<>/={}()*:;-"


def clip(x):
    return np.clip(x, 0.0, 1.0)


def ease(a, b, x):
    t = clip((x - a) / (b - a))
    return t * t * (3.0 - 2.0 * t)


def gaussian(x, center, w):
    return np.exp(-np.square((x - center) / w))


@lru_cache(256)
def font(size, weight=450):
    f = ImageFont.truetype(str(ROOT / "fonts" / "RobotoMono.ttf"), int(size))
    f.set_variation_by_axes([int(weight)])
    return f


def orbit(r, a, circle=False):
    if circle:
        u = r * np.cos(a)
        v = r * np.sin(a)
    else:
        z = np.sin(a) * math.sqrt(1 - INCLINATION * INCLINATION)
        scale = np.sqrt(r * r + RS * r * (1.0 - z) / (1.0 + z))
        u = scale * np.cos(a)
        v = scale * np.sin(a) * INCLINATION
    return X + C * u - S * v, Y + S * u + C * v


def screen(x, y):
    dx = x - X
    dy = y - Y
    return dx * C + dy * S, dy * C - dx * S


def bounds(x, y):
    return ease(365, 492, x) * ease(1121, 1068, x) * ease(-2, 57, y) * ease(485, 428, y)


def resample(x, y):
    return np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]


def smooth(img, size):
    return (
        np.asarray(
            Image.fromarray(np.uint8(clip(img) * 255)).filter(
                ImageFilter.GaussianBlur(size)
            ),
            dtype=np.float32,
        )
        / 255.0
    )


def grid(scale):
    y, x = np.mgrid[: H * scale, : W * scale].astype(np.float32)
    return (x + 0.5) / scale, (y + 0.5) / scale


def geometric(scale):
    x, y = grid(scale)
    u, v = screen(x, y)
    b = np.hypot(u, v)
    phi = np.arctan2(v, u)
    z = (
        v
        * math.sqrt(1.0 - INCLINATION**2)
        / np.maximum(np.hypot(u * INCLINATION, v), 0.001)
    )
    k = 0.5 * RS * (1 - z) ** 2
    r = b * b / np.maximum(0.01, k + np.sqrt(k * k + b * b * (1 - z * z)))
    rng = np.random.default_rng(CFG["seed"])
    taper = bounds(x, y)
    approaching = (
        1.0 - 0.51 * clip(u / np.maximum(1.0, r)) + 0.38 * clip(-u / np.maximum(1.0, r))
    )
    gas = clip((r - INNER + 9.0) / 9.0) * ease(398, 198, r)
    rim = clip(0.55 + 0.46 * np.cos(phi + 2.44))
    hit = ease(-4.0, -0.45, b - R)
    foreground = ease(-1.1, 1.3, v) * gas
    overlay = 1.0 - foreground * 0.995
    f = np.zeros((3, *x.shape), dtype=np.float32)
    cool, copper, white = f
    cool[:] += 0.032 * (1.0 + 0.58 * gaussian(x, 560, 450) * gaussian(y, 230, 270))
    cool[:] *= ease(R - 20, R + 5, b)
    cool[:] *= overlay
    weight = (0.44 + rim * 0.76) * overlay
    copper[:] += (
        weight
        * (
            0.39 * gaussian(b, R + 1, 5)
            + 0.28 * gaussian(b, R + 3, 17)
            + 0.1 * gaussian(b, R + 5, 41)
        )
        * hit
    )
    white[:] += weight * gaussian(b, R + 0.1, 0.56) * 3.45
    white[:] += weight * gaussian(b, R + 1.55, 1.1) * 0.58
    copper[:] += weight * gaussian(b, R + 3.0, 0.39) * 0.69
    white[:] += weight * 0.25 * gaussian(b, R + 5.6, 0.37)
    copper[:] += gaussian(b, R + 1, 2.4) * weight * 0.47
    cool[:] += 0.057 * gaussian(b, R + 12, 28) * weight * hit
    lower = clip(v / 32.0) * overlay
    d = b - R
    copper[:] += lower * (gaussian(d, 11, 7) * 0.44 + gaussian(d, 17, 17) * 0.09)
    for _ in range(21):
        lane = 4.0 + rng.exponential(11.0)
        strength = rng.uniform(0.06, 0.32) * math.exp(-lane / 30.0)
        copper[:] += (
            lower
            * gaussian(
                d,
                lane * (0.72 + 0.26 * np.sin(phi)) + 0.24 * np.sin(phi * 4.0 + lane),
                rng.uniform(0.27, 1.0),
            )
            * strength
        )

    boost = taper * approaching
    visible = boost * gas
    grad = gaussian(r, 134, 39)
    white[:] += boost * (
        1.91 * gaussian(r, INNER + 0.2, 1.4)
        + 1.35 * gaussian(r, INNER + 3, 1.22)
        + 0.44 * gaussian(r, INNER + 7, 2.0)
    )
    copper[:] += (
        boost
        * (0.73 * gaussian(r, INNER + 6, 8.3) + 0.55 * gaussian(r, INNER + 11, 23.0))
        * ease(INNER - 5, INNER + 2, r)
    )
    copper[:] += visible * (
        0.185 * gaussian(r, 174, 52) + 0.052 * gaussian(r, 198, 132)
    )
    cool[:] += visible * (0.053 * gaussian(r, 184, 123) + 0.024)
    spiral = (
        r
        + 1.82 * np.sin(0.095 * r + 6 * phi)
        + 0.78 * np.cos(phi * 11 - r * 0.059)
        + 0.42 * np.cos(phi * 22 + 0.055 * r)
    )
    texture = 0.62 + 0.38 * np.sin(r * 0.114 + phi * 5 + 0.72 * np.sin(phi * 17))
    fine = 0.59 + 0.41 * np.cos(r * 0.35 - phi * 9)
    for freq, gain, power, offset in [
        (0.92, 0.39, 9, 3.2),
        (1.43, 0.27, 9, -5),
        (0.383, 0.29, 28, 6),
        (0.224, 0.16, 64, 6),
    ]:
        fiber = np.power(
            0.5
            + 0.5
            * np.cos(spiral * freq + offset * phi + 1.85 * np.sin(0.114 * r + 3 * phi)),
            power,
        )
        copper[:] += fiber * visible * (0.5 + texture) * (0.91 * grad + 0.27) * gain
        cool[:] += fiber * visible * gain * (1.0 - grad) * 0.44
    filament = gaussian(r, INNER + 17.0 + 1.36 * np.sin(phi * 6), 0.76)
    white[:] += filament * boost * 0.82 * fine
    copper[:] += boost * gaussian(r, INNER - 6.2, 0.75) * 0.23
    spark = (
        boost
        * gaussian(r, INNER + 12.0, 15)
        * (0.23 + 0.64 * gaussian(u, -119.0, 59.0))
    )
    white[:] += spark * (0.48 + 0.32 * texture)
    cool[:] += spark * 0.11
    return f


@lru_cache(8192)
def type_particle(ch, size, fx, fy, angle=0):
    font_size = max(20, size * 3)
    tile = Image.new("L", (size * 8, size * 8))
    ImageDraw.Draw(tile).text(
        (size * 4 + fx, size * 4 + fy),
        ch,
        fill=255,
        font=font(font_size, 500 if size < 11 else 455),
        anchor="mm",
    )
    if angle:
        tile = tile.rotate(angle, resample=Image.Resampling.BICUBIC)
    out = tile.resize((size * 2, size * 2), Image.Resampling.LANCZOS)
    return np.asarray(out, np.float32) / 255.0


def stamp(plane, x, y, ch, size, power, angle=0):
    if power < 0.034:
        return
    i, ix = divmod(round(x * 4), 4)
    j, iy = divmod(round(y * 4), 4)
    if i < size or j < size or i + size >= plane.shape[1] or j + size >= plane.shape[0]:
        return
    plane[j - size : j + size, i - size : i + size] += (
        type_particle(ch, size, ix, iy, angle) * power
    )


def pin(plane, x, y, r, amount, stretch=1.0):
    h, w = plane.shape
    x0 = max(0, int(x - 3 * r * stretch))
    y0 = max(0, int(y - 3 * r))
    x1 = min(w, int(x + 3 * r * stretch + 1))
    y1 = min(h, int(y + 3 * r + 1))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    plane[y0:y1, x0:x1] += (
        np.exp(-(((xx + 0.5 - x) / (r * stretch)) ** 2) - ((yy + 0.5 - y) / r) ** 2)
        * amount
    )


def stars(f, scale, rng):
    for index in range(1850):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        fade = ease(0, 92, y) * ease(482, 391, y) * ease(0, 70, x) * ease(W, 1060, x)
        fade *= ease(232.0, 525, x) * ease(103, 179, math.hypot(x - X, y - Y))
        if fade < 0.02:
            continue
        bright = rng.random() ** 2 * 0.65
        layer = f[0 if index % 4 else 1]
        if index % 10 == 0:
            stamp(
                layer,
                x * scale,
                y * scale,
                rng.choice(list("+.:*01")),
                int(rng.integers(6, 13)) * scale,
                fade * bright * 1.35,
            )
        else:
            pin(
                layer,
                x * scale,
                y * scale,
                scale * rng.uniform(0.18, 0.78),
                fade * bright * 1.7,
            )
    for x, y, q in [
        (522, 122, 0.81),
        (1075, 338, 0.8),
        (894, 415, 0.63),
        (598, 54, 0.7),
        (469, 377, 0.53),
        (999, 82, 0.52),
        (570, 415, 0.49),
    ]:
        pin(f[0], x * scale, y * scale, 0.84 * scale, 1.9 * q)
        pin(f[0], x * scale, y * scale, 4.0 * scale, 0.23 * q)
        pin(f[0], x * scale, y * scale, 0.33 * scale, 0.94 * q, 11.0)
        pin(f[0], x * scale, y * scale, 3.65 * scale, 0.94 * q, 0.093)


def print_disk(f, scale, rng):
    for front in [False, True]:
        theta = np.linspace(0 if front else -math.pi, math.pi if front else 0.0, 4097)
        for r in np.arange(123, 418, 6.8 if front else 7.9):
            px, py = orbit(r, theta)
            lengths = resample(px, py)
            sz = int(rng.choice([7, 8, 9, 11, 12, 13, 14, 15]))
            loc = np.arange(rng.random() * sz, lengths[-1], sz * 0.74)
            xs, ys = np.interp(loc, lengths, px), np.interp(loc, lengths, py)
            u, _ = screen(xs, ys)
            intensity = (
                0.92 * gaussian(r, 146, 56)
                + 0.54 * gaussian(r, 220, 103)
                + 0.08 * gaussian(r, 310, 68)
            )
            amp = intensity * ease(420, 270, r) * bounds(xs, ys) * (1.05 - 0.37 * u / r)
            amp *= rng.uniform(0.42, 1.09) * rng.uniform(0.07, 1.42, len(xs))
            tags = rng.choice(list(GLYPHS), len(xs))
            layer = rng.choice([0, 0, 0, 1]) if r > 206 else rng.choice([0, 1, 1, 2])
            tangents = np.rad2deg(np.arctan2(np.gradient(ys), np.gradient(xs)))
            for x, y, power, ch, ang in zip(xs, ys, amp, tags, tangents):
                rot = ((ang + 90) % 180) - 90
                glyph_angle = int(round(-rot / 15.0)) * 15 if rng.random() < 0.34 else 0
                stamp(
                    f[layer], x * scale, y * scale, ch, sz * scale, power, glyph_angle
                )
    for r in [108, 115, 123, 132, 143, 157]:
        loc = np.arange(0, TAU, 7.3 / r)
        xs, ys = orbit(r, loc, True)
        _, v = screen(xs, ys)
        amp = (
            np.exp(-(r - 104.0) / 23.0)
            * rng.uniform(0.48, 1.47, len(xs))
            * (1.0 - 0.96 * ease(9, 21, v) * ease(83, 29, v))
        )
        for x, y, p, a in zip(xs, ys, amp, loc):
            rot = int(round(-math.degrees(a + T + math.pi / 2) / 15.0)) * 15
            stamp(
                f[1 if r < 130 else 0],
                x * scale,
                y * scale,
                rng.choice(list(GLYPHS)),
                (8 if r <= 115 else 10) * scale,
                p,
                rot % 360,
            )
    for _ in range(24000):
        r = 116 + rng.exponential(98)
        if r > 395:
            continue
        a = TAU * rng.random()
        x, y = orbit(r, a)
        scatter = 0.019 * (r - 90)
        x += rng.normal(0, scatter)
        y += rng.normal(0, scatter)
        if not (390 < x < 1118 and 12 < y < 468):
            continue
        p = rng.uniform(0.04, 1.2) * float(bounds(x, y)) * (1.26 - r / 410.0)
        pin(
            f[rng.choice([0, 0, 1, 2])],
            x * scale,
            y * scale,
            rng.uniform(0.14, 0.63) * scale,
            p,
        )


def backdrop(scale=2):
    rng = np.random.default_rng(CFG["seed"])
    f = geometric(scale)
    stars(f, scale, rng)
    print_disk(f, scale, rng)
    for plane in f:
        core = np.maximum(0.0, plane - 0.088)
        for radius, weight in [(1.28, 0.24), (4.9, 0.18), (14.0, 0.129), (31.0, 0.095)]:
            plane += smooth(core * 1.24, scale * radius) * weight
    return f


def tone(f):
    silver, ember, hot = np.maximum(0, f)
    cool = 1.11 * silver
    r = cool * 0.84 + ember * 1.25 + hot * 1.65
    g = cool * 0.97 + ember * 0.63 + hot * 1.28
    b = cool * 1.19 + ember * 0.261 + hot * 0.94
    rgb = np.stack([r, g, b], axis=2)
    rgb = 1.0 - np.exp(-rgb)
    return Image.fromarray(np.uint8(np.clip(rgb * 255 + 0.5, 0, 255)))
