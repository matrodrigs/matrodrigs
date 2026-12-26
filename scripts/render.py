import argparse
import json
import multiprocessing
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from codec import encode
from compose import paint
from field import CFG, ROOT, H, W, backdrop
from light import grade
from PIL import Image

ASSETS = ROOT / "assets"
PHASE = 0.105
COUNT = CFG["fps"] * CFG["seconds"]
SCALE = 2
BASE = None
LIGHT = False


def prepare(location, light):
    global BASE, LIGHT
    BASE = np.load(location, mmap_mode="r")
    LIGHT = light


def frame(index):
    phase = (PHASE + index / COUNT) % 1.0
    result = paint(BASE, phase, SCALE, LIGHT)
    return result.resize((W, H), Image.Resampling.LANCZOS)


def render_theme(canvas, only_static, workers, light):
    name = "horizon-light" if light else "horizon"
    prepare(canvas, light)
    still = paint(BASE, PHASE, SCALE, light)
    still.save(ASSETS / f"{name}.png")
    if only_static:
        return
    initial = still.resize((W, H), Image.Resampling.LANCZOS)
    with multiprocessing.Pool(
        workers, initializer=prepare, initargs=(canvas, light)
    ) as pool:
        others = pool.imap(frame, range(1, COUNT))
        size = encode(
            chain((initial,), others),
            ASSETS / f"{name}.gif",
            CFG["fps"],
            threshold=10 if light else 8,
        )
    print(f"{name}.gif: {size:,} bytes", flush=True)
    return size


def build(work, only_static, workers):
    canvas = work / "field.npy"
    np.save(canvas, grade(backdrop(SCALE), SCALE))
    sizes = {
        theme: render_theme(canvas, only_static, workers, theme == "light")
        for theme in ("dark", "light")
    }
    if only_static:
        return
    attribution = {
        "dimensions": [W, H],
        "frames": COUNT,
        "duration_seconds": CFG["seconds"],
        "source": "Procedural digital artwork for Mateus Rodrigues. Generated from a projection of orbiting type, individual glyphs, and a time-dependent distortion of the name.",
        "font": "Roboto Mono, SIL OFL 1.1",
        "font_source": "https://github.com/google/fonts/tree/main/ofl/robotomono",
        "gif_bytes": sizes,
        "render": "python scripts/render.py",
    }
    (ASSETS / "provenance.json").write_text(
        json.dumps(attribution, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stills", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    ASSETS.mkdir(exist_ok=True)
    with TemporaryDirectory() as tmp:
        try:
            build(Path(tmp), options.stills, options.workers)
        finally:
            BASE = None
