from field import tone
from identity import drain, draw_text
from light import beams, currents
from paper import tone_light


def paint(static, t, k, light):
    f = static.copy()
    currents(f, k, t)
    beams(f, k, t)
    marks = draw_text(f, t, k)
    drain(f, marks, t, k)
    return tone_light(f) if light else tone(f)
