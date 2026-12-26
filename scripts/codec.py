from io import BytesIO
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import GifImagePlugin, Image


def encode(frames, path, fps, threshold):
    if not 1 <= fps <= 50 or not 0 <= threshold <= 255:
        raise ValueError("Expected 1–50 fps and a threshold between 0 and 255")
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("Expected at least one RGB frame")
    palette = first.quantize(colors=255, method=Image.Quantize.MEDIANCUT).getpalette()
    colors = np.asarray(palette, dtype=np.uint8).reshape(-1, 3)
    if not 1 <= len(colors) <= 255:
        raise ValueError("Use 1 to 255 RGB colors, leaving one index for transparency")
    table = colors.tobytes().ljust(768, b"\0")
    values = colors.astype(np.int32)
    norms = np.sum(values * values, axis=1, dtype=np.int32)
    change = np.max(np.abs(values[:, None] - values), axis=2) > threshold
    cache = np.full(1 << 24, 255, dtype=np.uint8)
    header = Image.new("P", first.size)
    header.putpalette(table)
    data = BytesIO()
    data.writelines(GifImagePlugin.getheader(header, info={"loop": 0})[0])
    previous = None
    for index, frame in enumerate(chain([first], frames)):
        if frame.mode != "RGB" or frame.size != first.size:
            raise ValueError("All frames must be RGB images of the same dimensions")
        raw = np.frombuffer(frame.tobytes("raw", "RGBX"), "<u4")
        packed = (raw & 0xFFFFFF).reshape(first.height, first.width)
        current = cache[packed]
        unknown = current == 255
        if unknown.any():
            missing = np.unique(packed[unknown])
            for start in range(0, len(missing), 2048):
                batch = missing[start : start + 2048]
                rgb = ((batch[:, None] >> [0, 8, 16]) & 255).astype(np.int32)
                distances = norms - 2 * (rgb @ values.T)
                cache[batch] = distances.argmin(axis=1)
            current[unknown] = cache[packed[unknown]]
        if previous is None:
            x = y = 0
            block = current
            previous = current.copy()
            reference = current
        else:
            active = change[previous, current]
            active |= (current == reference) & (current != previous)
            rows = np.flatnonzero(active.any(axis=1))
            cols = np.flatnonzero(active.any(axis=0))
            if not rows.size:
                x = y = 0
                block = np.full((1, 1), 255, dtype=np.uint8)
            else:
                x, y = int(cols[0]), int(rows[0])
                region = np.s_[y : rows[-1] + 1, x : cols[-1] + 1]
                mask = active[region]
                block = np.where(mask, current[region], np.uint8(255))
                np.copyto(previous[region], block, where=mask)
        tile = Image.frombytes("P", block.shape[::-1], block.tobytes())
        ticks = round(100 * (index + 1) / fps) - round(100 * index / fps)
        options = {"disposal": 1, "duration": ticks * 10}
        if index:
            options["transparency"] = 255
        data.writelines(GifImagePlugin.getdata(tile, (x, y), **options))
    data.write(b";")
    return Path(path).write_bytes(data.getbuffer())
