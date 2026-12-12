"""Original ASCII accretion field, rendered offline into theme-aware GIFs.

Orbiting ASCII glyphs trace a tilted disk. Analytical fields describe
an artistic interpretation of accretion and lensing, not a relativity solver.
Motion is periodic, deterministic, and independent of the output frame rate.
"""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "profile.json").read_text(encoding="utf-8"))
ASSETS = ROOT / "assets"
FONT = ROOT / "fonts" / "RobotoMono.ttf"
W, H = CONFIG["width"], CONFIG["height"]
TAU = math.tau
CX, CY = 763, 253
TILT = -0.263
COS, SIN = math.cos(TILT), math.sin(TILT)
RS, EDGE, INNER = 35.0, 94, 113
INCLINATION = 0.209
CHARS = "00101101<>+={}*/:-01"
ORIGIN = (
    "Original procedural ASCII animation, scripts/render.py. Orbital type, "
    "lensed starlight and a tilted accretion disk. Artistic interpretation. "
    "Roboto Mono, SIL OFL 1.1."
)
THEMES = {
    "dark": {
        "background": (0, 0, 0),
        "text": (235, 235, 233),
        "muted": (181, 183, 181),
        "handle": (226, 165, 81),
    },
    "light": {
        "background": (255, 255, 255),
        "text": (31, 35, 40),
        "muted": (75, 83, 92),
        "handle": (152, 81, 6),
    },
}


@lru_cache(None)
def font(size, weight="Regular"):
    face = ImageFont.truetype(str(FONT), size)
    face.set_variation_by_name(weight)
    return face


def draw_identity(draw, theme):
    colors = THEMES[theme]
    for line_index, line in enumerate(CONFIG["name_lines"]):
        draw.text((48, 119 + 72 * line_index), line, font=font(62), fill=colors["text"])
    draw.text((51, 286), CONFIG["handle"], font=font(27, "Medium"), fill=colors["handle"])
    draw.text((51, 336), CONFIG["subtitle"], font=font(23, "Medium"), fill=colors["muted"])


def gauss(value, center, width):
    return np.exp(-(((value - center) / width) ** 2))


def smoothstep(start, end, value):
    p = np.clip((value - start) / (end - start), 0, 1)
    return p * p * (3 - 2 * p)


def project(u, v):
    return CX + u * COS - v * SIN, CY + u * SIN + v * COS


def orbit(radius, a):
    z = np.sin(a) * math.sqrt(1 - INCLINATION**2)
    scale = np.sqrt(radius**2 + RS * radius * (1 - z) / (1 + z))
    return project(scale * np.cos(a), scale * np.sin(a) * INCLINATION)


def circle(radius, a):
    return project(radius * np.cos(a), radius * np.sin(a))


def arc(x, y, spacing, rng):
    lengths = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    position = np.arange(rng.random() * spacing, lengths[-1], spacing)
    return np.interp(position, lengths, x), np.interp(position, lengths, y)


def screen(x, y):
    dx, dy = x - CX, y - CY
    return dx * COS + dy * SIN, -dx * SIN + dy * COS


def fade(x, y):
    return (
        smoothstep(395, 462, x)
        * smoothstep(W - 5, W - 55, x)
        * smoothstep(3, 55, y)
        * smoothstep(H - 8, H - 42, y)
    )


@lru_cache(None)
def glyph(char, size, half_x, half_y):
    f = font(size, "Regular" if size > 8 else "Medium")
    tile = Image.new("L", (size * 2, size * 2))
    ImageDraw.Draw(tile).text((size, size), char, font=f, fill=255, anchor="mm")
    mask = np.asarray(tile, dtype=np.float32) / 255
    if half_x:
        mask = 0.5 * (mask + np.roll(mask, 1, axis=1))
    if half_y:
        mask = 0.5 * (mask + np.roll(mask, 1, axis=0))
    return mask


def letters(field, x, y, energy, size, chars, moving=False):
    samples = 2 if moving else 1
    for sx, sy, e, char in zip(
        np.rint(x * samples).astype(int), np.rint(y * samples).astype(int), energy, chars
    ):
        px, half_x = divmod(sx, samples)
        py, half_y = divmod(sy, samples)
        if e < 0.028 or not (size <= px < W - size and size <= py < H - size):
            continue
        field[py - size : py + size, px - size : px + size] += glyph(char, size, half_x, half_y) * e


def starfield(layers, rng):
    for size, count in [(6, 420), (9, 95), (12, 24)]:
        x, y = rng.uniform([400, 8], [W, H - 8], (count, 2)).T
        r = np.hypot(x - CX, y - CY)
        energy = rng.uniform(0.14, 0.68, count) * fade(x, y) * smoothstep(110, 180, r)
        letters(layers[0], x, y, energy, size, rng.choice(list("..:..++*"), count))


def texture(layers, rng, front):
    angles = np.linspace(0 if front else -math.pi, math.pi if front else 0, 4097)
    for radius in np.arange(INNER, 360, 9.1 if front else 7.6):
        size = int(rng.choice([6, 7, 9, 10, 12, 13]))
        x, y = arc(*orbit(radius, angles), size * 0.86, rng)
        u, v = screen(x, y)
        strength = 0.9 * gauss(radius, 130, 55) + 0.6 * gauss(radius, 212, 110)
        strength *= rng.uniform(0.4, 0.8)
        power = strength * rng.uniform(0.15, 1.24, len(x)) * fade(x, y)
        power *= (1 - 0.33 * u / radius) * (0.82 if front else 0.96)
        if not front:
            power *= smoothstep(78, 121, np.hypot(u, v))
        if radius < 144:
            layer = 1 if radius % 15 > 3 else 2
        else:
            layer = rng.choice([0, 0, 0, 1]) if radius < 219 else 0
        letters(layers[layer], x, y, power, size, rng.choice(list(CHARS), len(x)))


def photon(layers, rng):
    for radius in [98, 106, 116, 125, 137, 151, 165]:
        angles = np.linspace(0, TAU, 1025)
        size = 6 if radius < 105 else 9
        x, y = arc(*circle(radius, angles), size * 0.85, rng)
        _, v = screen(x, y)
        power = rng.uniform(0.34, 1.31, len(x)) * np.exp(-(radius - EDGE) / 21)
        power *= np.where(v > 0, 0.77, 0.96)
        letters(layers[1 if radius < 112 else 0], x, y, power, size, rng.choice(list(CHARS), len(x)))


def filaments(layers, front):
    y, x = np.mgrid[:H, :W].astype(np.float32)
    u, v = screen(x, y)
    b = np.hypot(u, v)
    s = np.hypot(u * INCLINATION, v)
    z = v * math.sqrt(1 - INCLINATION**2) / np.maximum(s, 0.001)
    k = 0.5 * RS * (1 - z) ** 2
    r = b**2 / np.maximum(0.01, k + np.sqrt(k * k + b * b * (1 - z * z)))
    a = np.arctan2(v, u * INCLINATION)
    angle = np.arctan2(v, u)
    if not front:
        phase = 0.65 + 0.33 * np.cos(angle + 2.47)
        layers[1] += phase * (0.38 * gauss(b, EDGE + 2, 3.5) + 0.14 * gauss(b, EDGE + 5, 10))
        layers[2] += (0.36 + 0.8 * phase) * gauss(b, EDGE, 0.78)
        layers[1] += 0.29 * gauss(b, EDGE + 4, 0.56)
    weight = fade(x, y) * (1 - 0.41 * u / np.maximum(1, r))
    edge = smoothstep(INNER - 1, INNER + 4, r) * smoothstep(335, 231, r)
    if front:
        shade = 1 - 0.86 * edge * smoothstep(1, 17, v)
        layers *= shade
        weight *= v >= 0
    else:
        weight *= v < 0
    shine = 0.6 + 0.22 * np.cos(r * 0.089 + a * 4) + 0.18 * np.cos(0.037 * r - a * 8)
    layers[1] += weight * (0.19 * gauss(r, INNER + 10, 16) + 0.06 * gauss(r, 149, 45)) * edge
    lanes = (0.5 + 0.5 * np.sin(r * 1.06 + 1.9 * np.sin(3 * a + r * 0.15))) ** 8
    layers[1] += weight * shine * 0.24 * lanes * gauss(r, 135, 66) * edge
    layers[2] += weight * (1.06 * gauss(r, INNER + 2, 1.9) + 0.48 * gauss(r, INNER + 6, 1.2))
    layers[0] += weight * 0.15 * lanes * gauss(r, 185, 116) * edge


def background():
    layers = np.zeros((3, H, W), dtype=np.float32)
    rng = np.random.default_rng(CONFIG["seed"])
    starfield(layers, rng)
    filaments(layers, False)
    texture(layers, rng, False)
    photon(layers, rng)
    filaments(layers, True)
    texture(layers, rng, True)
    for layer in layers:
        soft = Image.fromarray(np.clip(layer * 255, 0, 255).astype(np.uint8))
        for radius, strength in [(2, 0.25), (9, 0.17), (23, 0.09)]:
            layer += np.asarray(soft.filter(ImageFilter.GaussianBlur(radius))) * (strength / 255)
    return layers


def currents():
    rng = np.random.default_rng(CONFIG["seed"] + 1)
    paths = []
    for r, size, color, segment, strength in [
        (100, 8, 2, 1, 0.83),
        (120, 10, 2, 2, 0.92),
        (142, 12, 1, 2, 1.2),
        (175, 11, 0, 3, 1.21),
        (217, 13, 0, 3, 1.17),
        (267, 11, 1, 4, 0.96),
        (318, 12, 0, 5, 0.84),
    ]:
        a = np.linspace(0, TAU, 4097)
        x, y = circle(r, a) if r == 100 else orbit(r, a)
        lengths = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
        progress = 0.86 * lengths / lengths[-1] + 0.14 * a / TAU
        count = int(lengths[-1] / (segment * size * 1.08))
        start = rng.random()
        phase = (np.arange(count) + rng.uniform(-0.09, 0.09, count)) / count
        pulse = smoothstep(0.02, 1, np.cos(TAU * (phase * (2 if segment == 1 else 1) + start)))
        energy = strength * rng.uniform(0.62, 1.31, count) * pulse**0.53
        chars = rng.choice(list(CHARS), count)
        paths.append((r, size, color, progress, x, y, phase, energy, chars, segment))
    return paths


def flow(layers, paths, t):
    for r, size, color, progress, xs, ys, phase, energy, chars, segment in paths:
        pos = np.concatenate([((phase - t + i) / segment) % 1 for i in range(segment)])
        x, y = np.interp(pos, progress, xs), np.interp(pos, progress, ys)
        u, v = screen(x, y)
        e = np.tile(energy, segment) * fade(x, y) * (1 - 0.26 * u / r)
        if r == 100:
            e *= 1 - 0.9 * smoothstep(15, 25, v) * smoothstep(73, 39, v)
        else:
            e *= 0.85 + 0.15 * np.tanh(v / 17)
        letters(layers[color], x, y, e, size, np.tile(chars, segment), moving=True)


def infall(layers, t):
    for i, (start, end) in enumerate([(242, 309), (55, 254), (442, 272)]):
        chars = (CONFIG["name_lines"][-1] + "0101", "{0110}01", ">01<1101")[i]
        p = (np.arange(len(chars)) / len(chars) + (1 if i else 2) * t) % 1
        q = 1 - p
        if i == 0:
            x = 385 + 148 * p + 107 * p * p
            y = start * q**3 + 3 * 248 * q * q * p + 3 * 365 * q * p * p + end * p**3
        elif i == 1:
            x = 403 * q**3 + 3 * 602 * q * q * p + 3 * 466 * q * p * p + 597 * p**3
            y = start + (end - start) * (0.71 * p + 0.29 * p * p)
        else:
            x = 1108 - 144 * p - 100 * p * p
            y = start * q**3 + 3 * 426 * q * q * p + 3 * 303 * q * p * p + end * p**3
        e = np.sin(np.pi * p) ** 1.45 * (0.91 if i == 0 else 0.56)
        letters(layers[0], x, y, e * q, 14, chars, moving=True)
        letters(layers[1], x, y, e * p, 14, chars, moving=True)


def rays():
    paths = []
    y, x = np.mgrid[:H, :W].astype(np.float32)
    u, v = screen(x, y)
    for radius, scale, fast in [(EDGE, 1, 2), (119, 0.86, 1), (155, 0.49, 1), (236, 0.36, 1)]:
        a = np.linspace(0, TAU, 4097)
        xs, ys = circle(radius, a) if radius == EDGE else orbit(radius, a)
        lengths = np.r_[0, np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))]
        d = np.interp(np.linspace(0, lengths[-1], int(lengths[-1] * 2), endpoint=False), lengths, a)
        xs, ys = circle(radius, d) if radius == EDGE else orbit(radius, d)
        intensity = Image.new("L", (W, H))
        draw = ImageDraw.Draw(intensity)
        draw.line(list(zip(xs, ys)), fill=230, width=3)
        area = np.asarray(intensity.filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32) / 255
        area += 0.19 * np.asarray(intensity.filter(ImageFilter.GaussianBlur(6.0)), dtype=np.float32) / 255
        iy, ix = np.nonzero(area > 0.055)
        angle = np.arctan2(v[iy, ix], u[iy, ix] * (1 if radius == EDGE else INCLINATION)) % TAU
        offset = np.interp(angle, a, lengths) * TAU / lengths[-1]
        strength = area[iy, ix] * scale
        paths.append((iy, ix, offset, strength, fast))
    return paths


def highlights(layers, beams, t):
    for i, (y, x, offset, strength, speed) in enumerate(beams):
        angle = offset + t * TAU * speed + [2.3, 4.1, 3.6, 0.42][i]
        energy = strength * ((0.5 + 0.5 * np.cos(angle)) ** 48 + 0.24 * (0.5 - 0.5 * np.cos(angle)) ** 54)
        layers[1, y, x] += energy
        layers[2, y, x] += energy * 0.74


@lru_cache(None)
def palette(theme):
    colors = THEMES[theme]
    ramps = (
        (
            [255, 255, 252],
            [255, 245, 220],
            [255, 231, 174],
            [255, 212, 133],
            [255, 194, 91],
            [255, 167, 53],
            [255, 146, 34],
        )
        if theme == "dark"
        else (
            [24, 28, 32],
            [46, 35, 27],
            [72, 41, 13],
            [99, 52, 8],
            [131, 65, 6],
            [155, 78, 6],
            [177, 85, 7],
        )
    )
    bg = np.array(colors["background"])
    data = list(bg)
    for j, end in enumerate(ramps):
        count = 62 if j == 0 else 32
        for p in np.linspace(0, 1, count + 1)[1:]:
            data.extend(np.rint(bg + (end - bg) * p**1.22).astype(int))
    return bytes(data + [0, 0, 0])


def indexed(layers):
    cool, warm, hot = layers
    total = cool * 0.89 + warm + hot
    hue = (0.97 * warm + 0.235 * hot) / np.maximum(total, 0.022)
    hue = np.clip(hue * (1 - 0.69 * np.maximum(0, total - 1)), 0, 1)
    tone = np.rint(hue * 6)
    value = np.minimum(total, 1) ** (1 / 1.22)
    step = np.rint(value * 32)
    return np.where((tone == 0) | (step == 0), np.rint(62 * value), 62 + (tone - 1) * 32 + step).astype(
        np.uint8
    )


def identity(theme):
    image = Image.new("RGB", (389, H), THEMES[theme]["background"])
    draw_identity(ImageDraw.Draw(image), theme)
    table = Image.new("P", (1, 1))
    table.putpalette(palette(theme))
    title = np.array(image.quantize(palette=table, dither=Image.Dither.NONE))
    title[title == title[0, 0]] = 0
    return title


def make_frame(plane, theme, title):
    plane = plane.copy()
    plane[:, : title.shape[1]] = title
    frame = Image.frombytes("P", (W, H), plane.tobytes())
    frame.putpalette(palette(theme))
    return frame


def frames(count):
    base = background()
    paths = currents()
    beams = rays()
    for i in range(count):
        t = i / count
        layers = base.copy()
        highlights(layers, beams, t)
        infall(layers, t)
        flow(layers, paths, t)
        yield indexed(layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills", action="store_true", help="Only render static previews")
    args = parser.parse_args()
    ASSETS.mkdir(exist_ok=True)
    sizes = {}
    total = 1 if args.stills else CONFIG["frames"]
    planes = []
    for i, plane in enumerate(frames(total)):
        planes.append(plane)
        if i % 50 == 0:
            print(f"Rendered {i}/{total}", flush=True)
    for theme in THEMES:
        stem = "field-light" if theme == "light" else "field"
        title = identity(theme)
        images = [make_frame(plane, theme, title) for plane in planes]
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Source", ORIGIN)
        meta.add_text("Theme", theme)
        images[0].convert("RGB").save(ASSETS / f"{stem}-static.png", pnginfo=meta)
        if args.stills:
            continue
        images[0].save(
            ASSETS / f"{stem}.gif",
            save_all=True,
            append_images=images[1:],
            duration=CONFIG["frame_duration_ms"],
            loop=0,
            optimize=True,
            disposal=1,
            comment=ORIGIN.encode(),
        )
        del images
        sizes[theme] = (ASSETS / f"{stem}.gif").stat().st_size
        print(f"Rendered {theme}: {sizes[theme]:,} bytes", flush=True)
    if not args.stills:
        report = {
            "dimensions": [W, H],
            "frames": CONFIG["frames"],
            "duration_seconds": CONFIG["frames"] * CONFIG["frame_duration_ms"] / 1000,
            "gif_bytes": sizes,
            "source": ORIGIN,
            "font_source": "https://github.com/google/fonts/tree/main/ofl/robotomono",
            "loop": "Seven orbital currents, four traveling highlights and three fading streams repeat at the loop boundary.",
            "motion": "Orbital paths use a depth-dependent projection. The inner arcs move faster than the outer disk. The identity stays fixed.",
            "ascii": "Roboto Mono glyphs, analytical light filaments and a soft halo.",
        }
        (ASSETS / "provenance.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
