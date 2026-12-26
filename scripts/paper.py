from functools import lru_cache

import numpy as np
from field import R, W, X, Y, ease, gaussian, screen
from PIL import Image


@lru_cache
def shadow(scale):
    extent = int(R) + 31
    box = np.s_[
        int(Y - extent) * scale : int(Y + extent) * scale,
        int(X - extent) * scale : int(X + extent) * scale,
    ]
    y, x = np.mgrid[box].astype(np.float32)
    u, v = screen((x + 0.5) / scale, (y + 0.5) / scale)
    d = np.hypot(u, v) - R
    flow = ease(12, 22, v) * ease(68, 39, v)
    mask = ease(1.4, 0.1, d) * (1.0 - flow) + flow * ease(27.0, -13.0, d)
    rim = gaussian(d, -0.6, 0.82) * (1.0 - flow)
    edge = gaussian(d, -1.9, 5.5) * 0.24 * (1.0 - flow)
    return box, mask, rim, edge


def tone_light(f):
    scale = f.shape[2] // W
    slate, amber, hot = f
    slate = np.maximum(0, slate - 0.024)
    density = slate + amber + hot
    bronze = ease(0.23, 0.88, (amber + 0.46 * hot) / (density + 0.001))
    alpha = 1.0 - np.exp(-1.38 * density)
    box, mask, rim, edge = shadow(scale)
    disc = 0.97 * hot[box] + 0.56 * amber[box] + 0.81 * slate[box] + edge + 1.8 * rim
    output = np.empty((*slate.shape, 3), dtype=np.uint8)
    for channel, ink, metal, base, k in [
        (0, 17, 159, 8, 1.52),
        (1, 27, 68, 15, 0.97),
        (2, 40, 12, 24, 0.52),
    ]:
        col = 255.0 - alpha * ((255.0 - ink) - (metal - ink) * bronze)
        inner = base + (255.0 - base) * (1.0 - np.exp(-k * disc))
        col[box] += mask * (inner - col[box])
        output[:, :, channel] = np.uint8(np.clip(col + 0.5, 0, 255))
    return Image.fromarray(output)
