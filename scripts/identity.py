import math
from functools import lru_cache

import numpy as np
from field import CFG, TAU, clip, ease, font, pin, stamp
from PIL import Image, ImageDraw


def word(text, point, weight, tracking, w=540, h=100):
    k = 6
    canvas = Image.new("L", (w * k, h * k))
    draw = ImageDraw.Draw(canvas)
    face = font(round(point * k), weight)
    x = 3 * k
    for c in text:
        draw.text((round(x), round((h - 25) * k)), c, font=face, anchor="ls", fill=255)
        x += face.getlength(c) + tracking * k
    return canvas


def flat(text, size, weight, track, scale):
    mask = word(text, size, weight, track, w=520, h=76)
    return (
        np.array(
            mask.resize((520 * scale, 76 * scale), Image.Resampling.LANCZOS), np.float32
        )
        / 255.0
    )


@lru_cache
def fixed(scale):
    canvas = np.zeros((3, 148 * scale, 495 * scale), np.float32)
    ratio = 0.85
    name = flat(CFG["handle"], 26 * ratio, 530, 0.32 * ratio, scale)
    course = flat(CFG["study"] + " at", 24 * ratio, 420, 0.08 * ratio, scale)
    uni = flat(CFG["school"], 24 * ratio, 565, 0.08 * ratio, scale)

    def at(x, y, img, color):
        i, j = round(x * scale), round((y - 51) * scale)
        w = min(img.shape[1], canvas.shape[2] - i)
        canvas[:, j : j + img.shape[0], i : i + w] += (
            np.array(color, np.float32)[:, None, None] * img[None, :, :w]
        )

    baseline = 51 + 45 * ratio
    at(49, 51, name, [0.07, 1.66, 0.54])
    at(49, baseline, course, [0.88, 0.03, 0.215])
    at(49 + 290 * ratio, baseline, uni, [1.19, 0.056, 0.38])
    return canvas


def strength(t, line):
    return (
        0.15 + 0.85 * (0.5 + 0.5 * math.cos(TAU * (t * 2 - 0.13 - 0.158 * line))) ** 2.5
    )


@lru_cache
def matrix(line, scale):
    word_mask = word(CFG["name"][line], 73, 515, -3.55)
    src = (
        np.asarray(word_mask.resize((1620, 300), Image.Resampling.LANCZOS), np.float32)
        / 255.0
    )
    width = [320, 442][line]
    v, u = np.mgrid[0 : 100 * scale, : width * scale].astype(np.float32)
    x = (u + 0.5) / scale
    y = (v + 0.5) / scale
    end = [242.0, 362.0][line]
    rng = np.random.default_rng(119 + line)
    jitter = rng.uniform(0, 1, size=(105, 450))
    scatter = jitter[np.int32(y), np.int32(x)]
    sweep = rng.uniform(0, 1, size=102)[np.int32(y)]
    return src, x, y, end, scatter, sweep


def sample(arr, x, y):
    ix = x.astype(np.int32)
    iy = y.astype(np.int32)
    ux = x - ix
    uy = y - iy
    return (arr[iy, ix] * (1.0 - ux) + arr[iy, ix + 1] * ux) * (1.0 - uy) + (
        arr[iy + 1, ix] * (1.0 - ux) + arr[iy + 1, ix + 1] * ux
    ) * uy


def draw_text(f, t, scale):
    h = fixed(scale)
    f[:, round(259 * scale) : round(259 * scale) + h.shape[1], : h.shape[2]] += h
    markers = []
    for line in range(2):
        src, x, y, end, scatter, sweep = matrix(line, scale)
        pulse = strength(t, line)
        w = clip((x - 42) / (end - 42))
        bend = (0.35 + 0.65 * pulse) * w**4.5
        pull = (4.5 + 14.5 * pulse) * w**5.8
        dx = pull * (0.74 + 0.35 * np.cos((y - 51.0) * 0.063))
        sx = (x - dx) * 3.0 - 0.5
        sy = (
            y - bend * (5.5 if line == 0 else 9.0) + bend * (y - 55) * 0.13
        ) * 3.0 - 0.5
        m = sample(
            src, np.clip(sx, 0, src.shape[1] - 2), np.clip(sy, 0, src.shape[0] - 2)
        )
        attack = ease(end - 52, end + 9, x) * (0.28 + 0.72 * pulse)
        flake = ease(end - 8, end + 19, x) * (pulse**1.44)
        wave = 0.5 + 0.5 * np.cos(0.38 * x + 12.5 * y - TAU * 7 * t)
        m *= 1.0 - ease(0.6, 1.0, scatter * 0.55 + sweep * 0.2 + wave * 0.25) * flake
        ox = 48 * scale
        oy = (102 + 74 * line) * scale
        hh, ww = m.shape
        sub = f[:, oy : oy + hh, ox : ox + ww]
        sub[0] += m * (2.38 - attack * 2.29)
        sub[1] += m * (0.18 + attack * 1.83)
        sub[2] += m * (0.66 - 0.08 * attack)
        trail = (x - end - 5.0) * flake
        echo = sample(
            src,
            np.clip(
                sx - 3 * (16.0 + 32 * sweep + 12 * wave) * flake, 0, src.shape[1] - 2
            ),
            np.clip(sy - 0.27 * trail, 0, src.shape[0] - 2),
        )
        dust = (
            echo
            * flake
            * ease(0.6, 0.96, scatter * 0.71 + sweep * 0.29)
            * ease(end + 60, end + 14, x)
        )
        sub[1] += dust * 0.69
        sub[2] += dust * 0.74
        markers.append(
            (
                48 + end + 0.89 * (6.5 + 12.5 * pulse),
                oy / scale + 55 + (5.5 if not line else 9) * (0.35 + 0.65 * pulse),
            )
        )
    return markers


def paths(line, marker, s, start=0):
    x, y = marker
    a = 1.0 - s
    if line == 0:
        px = a * a * a * x + 3 * a * a * s * 395 + 3 * a * s * s * 457 + s**3 * 565
        py = (
            a * a * a * (y + start)
            + 3 * a * a * s * (y + start * 0.75 + 2)
            + 3 * a * s * s * (y + 71 + start * 0.4)
            + s**3 * 196
        )
    else:
        px = a * a * a * x + 3 * a * a * s * 471 + 3 * a * s * s * 536 + s**3 * 653
        py = (
            a * a * a * (y + start)
            + 3 * a * a * s * (y + start * 0.7 + 12)
            + 3 * a * s * s * (329 + start * 0.28)
            + s**3 * 287
        )
    return px, py


@lru_cache
def seeds(line):
    rng = np.random.default_rng(114 + line)
    n = 152 + line * 95
    return (
        rng.random(n),
        rng.normal(0.0, 8.0, n),
        rng.normal(0.0, 1.0, n),
        rng.uniform(0.25, 1.47, n),
        rng.uniform(0.18, 0.63, n),
    )


def drain(f, marks, t, scale):
    for line, mark in enumerate(marks):
        pulse = strength(t, line)
        ph, offset, spread, light, sz = seeds(line)
        p = (ph + t * 2.0) % 1.0
        s = 0.28 * p + 0.72 * p * p
        x, y = paths(line, mark, s, offset)
        y += spread * (1.7 + 10 * p)
        val = (
            light
            * ease(0.0, 0.05, p)
            * ease(1.0, 0.47, p)
            * (0.62 + 1.15 * pulse)
            * (0.73 + 0.27 * np.sin(p * 13.0 - TAU * t * 2))
        )
        for i in range(len(x)):
            if val[i] < 0.06:
                continue
            pin(
                f[i % 3],
                x[i] * scale,
                y[i] * scale,
                sz[i] * scale,
                val[i],
                1.5 + 2.3 * p[i] ** 3,
            )
        name = CFG["name"][line]
        trail = ("{" + name + "}" if line == 0 else name) + "<>1"
        for j, chars in enumerate((trail, "01>0101", "{+0:0=/1}")):
            p = (
                np.arange(len(chars)) / len(chars)
                + (t * (2 if j != 1 else 3) + 0.031 * j)
            ) % 1.0
            s = 0.50 * p + 0.50 * p * p
            x, y = paths(line, mark, s, [0.0, -10.0, 11.0][j])
            y += np.sin(s * 9 + j + line) * (0.9 + s * 6)
            a = (
                (0.58 + 0.42 * np.sin(TAU * (p - t * 2) + j * 3.4))
                * ease(0, 0.071, p)
                * ease(0.99, 0.47, p)
                * [1.34, 0.48, 0.36][j]
            )
            for i, (xx, yy, cc, amp) in enumerate(zip(x, y, chars, a)):
                size = int(([15, 11, 9][j] - 3 * s[i]) * scale)
                stamp(f[0], xx * scale, yy * scale, cc, size, amp * (1.0 - s[i]))
                stamp(f[1], xx * scale, yy * scale, cc, size, amp * (s[i] + 0.06))
        for j in [0, 1]:
            p = np.linspace(0, 1, 116)
            x, y = paths(line, mark, p, [-4, 5][j])
            y += np.sin(p * 9.0 + j * 3 + line) * (1.0 + p * 5.0)
            val = (
                ease(0.75, 0.0, p)
                * (0.32 + 0.68 * pulse)
                * (0.6 + 0.40 * np.sin(p * 16.0 - t * TAU * 2))
            )
            for xx, yy, power in zip(x, y, val):
                if power > 0.07:
                    pin(f[2], xx * scale, yy * scale, 0.36 * scale, power * 0.48, 2.0)
        light_t = (2 * t - 0.13 - 0.158 * line + 0.08) % 1.0
        x0, y0 = mark
        for ribbon in range(5):
            p = (light_t + 0.013 * ribbon) % 1.0
            q = np.linspace(0, 0.213, 58)
            angle = TAU * (ribbon * 0.382 + t * 2)
            s = clip(0.95 * p + 0.05 * p * p - q)
            bend = math.sin(angle) * 11.0
            xx, yy = paths(line, mark, s, bend)
            yy += s * (1.0 - s) * math.sin(2.1 * ribbon + 0.43) * 62
            fade = ease(-0.08, 0.18, p) * ease(1.0, 0.69, p)
            glow = np.exp(-q * 22.0) * fade * ease(0.0, 0.022, s)
            for i in range(0, len(q), 2):
                if glow[i] < 0.03:
                    continue
                pin(
                    f[1],
                    xx[i] * scale,
                    yy[i] * scale,
                    0.49 * scale,
                    0.69 * glow[i],
                    2.36,
                )
                pin(
                    f[2],
                    xx[i] * scale,
                    yy[i] * scale,
                    0.46 * scale,
                    0.32 * glow[i],
                    1.7,
                )
            pin(f[2], xx[0] * scale, yy[0] * scale, 0.92 * scale, glow[0] * 1.73)
            pin(f[1], xx[0] * scale, yy[0] * scale, 3.5 * scale, glow[0] * 0.22)
        if pulse > 0.29:
            pin(
                f[1],
                (x0 - 3) * scale,
                (y0 + 1) * scale,
                scale * 8.0,
                0.085 * pulse,
                1.52,
            )
