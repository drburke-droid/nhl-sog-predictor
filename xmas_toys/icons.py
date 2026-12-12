"""
Simple drawings of the toys for their boxes: flat shapes in the box's ink colour, like the line cuts on cheap
cartons.  Each is generic (a fashion doll, a toy car, a cube puzzle), never a copy of a character or a logo.

draw(im, toy, box, ink) draws toy's picture inside box = (x0, y0, x1, y1).  A toy gets its own drawing by its id
(KEYS) and falls back on its category.
"""
import math
import random

from PIL import Image, ImageDraw


def _canvas(box, k=3):
    x0, y0, x1, y1 = box
    w, h = int((x1 - x0) * k), int((y1 - y0) * k)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    return lay, ImageDraw.Draw(lay), w, h


def _paste(im, lay, box):
    x0, y0, x1, y1 = [int(v) for v in box]
    lay = lay.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    im.paste(lay, (x0, y0), lay)


def _ink(ink, a=255):
    return tuple(ink) + (a,)


def doll(d, w, h, ink, rng):
    cx = w / 2
    s = min(w, h * 0.45)
    hr = s * 0.13
    d.ellipse([cx - hr * 1.6, h * 0.10, cx + hr * 1.6, h * 0.10 + hr * 4.2], fill=_ink(ink, 200))      # hair
    d.ellipse([cx - hr, h * 0.12, cx + hr, h * 0.12 + hr * 2.2], fill=_ink(ink))
    d.rectangle([cx - hr * 0.35, h * 0.12 + hr * 2.1, cx + hr * 0.35, h * 0.12 + hr * 2.8], fill=_ink(ink))
    top = h * 0.12 + hr * 2.7
    d.polygon([(cx - s * 0.18, top), (cx + s * 0.18, top), (cx + s * 0.10, top + h * 0.16),
               (cx + s * 0.36, h * 0.78), (cx - s * 0.36, h * 0.78), (cx - s * 0.10, top + h * 0.16)], fill=_ink(ink))
    for sx in (-1, 1):
        d.line([(cx + sx * s * 0.17, top + 6), (cx + sx * s * 0.30, top + h * 0.22)], fill=_ink(ink), width=int(s * 0.07))
        d.line([(cx + sx * s * 0.08, h * 0.78), (cx + sx * s * 0.08, h * 0.95)], fill=_ink(ink), width=int(s * 0.07))


def plush(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.58
    s = min(w, h) * 0.42
    for sx in (-1, 1):
        d.ellipse([cx + sx * s * 0.62 - s * 0.22, cy - s * 1.22, cx + sx * s * 0.62 + s * 0.22, cy - s * 0.78], fill=_ink(ink))
    d.ellipse([cx - s * 0.62, cy - s * 1.2, cx + s * 0.62, cy - s * 0.1], fill=_ink(ink))            # head
    d.ellipse([cx - s * 0.75, cy - s * 0.25, cx + s * 0.75, cy + s * 0.95], fill=_ink(ink))           # body
    for sx in (-1, 1):
        d.ellipse([cx + sx * s * 0.75 - s * 0.25, cy - s * 0.05, cx + sx * s * 0.75 + s * 0.25, cy + s * 0.45], fill=_ink(ink))
        d.ellipse([cx + sx * s * 0.4 - s * 0.28, cy + s * 0.7, cx + sx * s * 0.4 + s * 0.28, cy + s * 1.05], fill=_ink(ink))


def figure(d, w, h, ink, rng):
    cx = w / 2
    s = min(w, h * 0.6)
    lw = int(s * 0.12)
    d.ellipse([cx - s * 0.12, h * 0.08, cx + s * 0.12, h * 0.08 + s * 0.24], fill=_ink(ink))
    d.line([(cx, h * 0.08 + s * 0.22), (cx, h * 0.55)], fill=_ink(ink), width=int(s * 0.2))
    d.line([(cx - s * 0.1, h * 0.27), (cx - s * 0.38, h * 0.18)], fill=_ink(ink), width=lw)
    d.line([(cx + s * 0.1, h * 0.27), (cx + s * 0.36, h * 0.44)], fill=_ink(ink), width=lw)
    d.line([(cx - s * 0.05, h * 0.55), (cx - s * 0.22, h * 0.92)], fill=_ink(ink), width=lw)
    d.line([(cx + s * 0.05, h * 0.55), (cx + s * 0.22, h * 0.92)], fill=_ink(ink), width=lw)


def car(d, w, h, ink, rng):
    s = w * 0.92
    x0, y = (w - s) / 2, h * 0.62
    d.polygon([(x0, y), (x0 + s * 0.05, y - s * 0.12), (x0 + s * 0.30, y - s * 0.15), (x0 + s * 0.45, y - s * 0.28),
               (x0 + s * 0.70, y - s * 0.28), (x0 + s * 0.82, y - s * 0.15), (x0 + s, y - s * 0.12), (x0 + s, y)],
              fill=_ink(ink))
    for fx in (0.2, 0.8):
        r = s * 0.11
        cx = x0 + s * fx
        d.ellipse([cx - r, y - r * 0.6, cx + r, y + r * 1.4], fill=_ink(ink))
    for k in range(3):                     # speed lines
        yy = y - s * (0.05 + 0.07 * k)
        d.line([(x0 - s * 0.02, yy), (x0 - s * 0.22 + k * s * 0.05, yy)], fill=_ink(ink, 180), width=int(s * 0.025))


def cube(d, w, h, ink, rng):
    s = min(w, h) * 0.42
    cx, cy = w / 2, h * 0.52
    cols = [(220, 40, 40), (40, 120, 220), (250, 210, 40), (40, 170, 80), (250, 250, 250), (250, 130, 30)]

    def face(o, a, b, seed):
        r = random.Random(seed)
        for i in range(3):
            for j in range(3):
                p = [(o[0] + a[0] * (i + u) / 3 + b[0] * (j + v) / 3, o[1] + a[1] * (i + u) / 3 + b[1] * (j + v) / 3)
                     for u, v in ((0.08, 0.08), (0.92, 0.08), (0.92, 0.92), (0.08, 0.92))]
                d.polygon(p, fill=r.choice(cols) + (255,))
    k = 0.58
    top = (cx, cy - s)
    face((cx - s * 0.87, cy - s * 0.5), (s * 0.87, -s * 0.5), (s * 0.87, s * 0.5), 1)          # top
    face((cx - s * 0.87, cy - s * 0.5), (s * 0.87, s * 0.5), (0, s), 2)                       # left
    face((cx, cy), (s * 0.87, -s * 0.5), (0, s), 3)                                          # right
    d.polygon([(cx - s * 0.87, cy - s * 0.5), top, (cx + s * 0.87, cy - s * 0.5), (cx + s * 0.87, cy + s * 0.5),
               (cx, cy + s), (cx - s * 0.87, cy + s * 0.5)], outline=(20, 20, 20, 255), width=int(s * 0.05))


def hoop(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.55
    rx, ry = w * 0.42, h * 0.16
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=_ink(ink), width=int(w * 0.06))
    figure(d, w, h, ink, rng)


def coil(d, w, h, ink, rng):
    cx = w / 2
    for i in range(14):
        y = h * 0.25 + i * h * 0.035
        d.ellipse([cx - w * 0.32, y - h * 0.06, cx + w * 0.32, y + h * 0.06], outline=_ink(ink), width=int(w * 0.025))


def sketch_screen(d, w, h, ink, rng):
    d.rounded_rectangle([w * 0.06, h * 0.22, w * 0.94, h * 0.82], radius=int(w * 0.08), fill=(200, 30, 30, 255))
    d.rectangle([w * 0.16, h * 0.30, w * 0.84, h * 0.68], fill=(190, 190, 185, 255))
    pts = [(w * 0.22, h * 0.6), (w * 0.22, h * 0.4), (w * 0.4, h * 0.4), (w * 0.4, h * 0.55), (w * 0.6, h * 0.55),
           (w * 0.6, h * 0.36), (w * 0.78, h * 0.36)]
    d.line(pts, fill=(60, 60, 60, 255), width=int(w * 0.012))
    for fx in (0.16, 0.84):
        r = w * 0.06
        d.ellipse([w * fx - r, h * 0.75 - r, w * fx + r, h * 0.75 + r], fill=(245, 245, 240, 255))


def potato(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.56
    d.ellipse([cx - w * 0.3, cy - h * 0.3, cx + w * 0.3, cy + h * 0.32], fill=(190, 140, 80, 255))
    for sx in (-1, 1):
        d.ellipse([cx + sx * w * 0.1 - w * 0.07, cy - h * 0.14, cx + sx * w * 0.1 + w * 0.07, cy - h * 0.02], fill=(255, 255, 255, 255))
        d.ellipse([cx + sx * w * 0.1 - w * 0.03, cy - h * 0.10, cx + sx * w * 0.1 + w * 0.03, cy - h * 0.05], fill=(20, 20, 20, 255))
    d.ellipse([cx - w * 0.07, cy - h * 0.02, cx + w * 0.07, cy + h * 0.07], fill=(220, 60, 60, 255))
    d.chord([cx - w * 0.14, cy + h * 0.05, cx + w * 0.14, cy + h * 0.17], 0, 180, fill=(180, 30, 40, 255))
    d.rectangle([cx - w * 0.22, cy - h * 0.36, cx + w * 0.22, cy - h * 0.30], fill=_ink(ink))       # a hat brim
    d.rectangle([cx - w * 0.13, cy - h * 0.48, cx + w * 0.13, cy - h * 0.34], fill=_ink(ink))


def disc(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.55
    d.ellipse([cx - w * 0.42, cy - h * 0.12, cx + w * 0.42, cy + h * 0.12], fill=_ink(ink))
    d.ellipse([cx - w * 0.3, cy - h * 0.07, cx + w * 0.3, cy + h * 0.06], outline=_ink((255, 255, 255), 160), width=int(w * 0.015))


def rock(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.6
    for _ in range(40):                     # the straw nest
        a = rng.uniform(math.pi * 0.95, math.pi * 2.05)
        r = w * rng.uniform(0.25, 0.42)
        d.line([(cx + math.cos(a) * r * 0.4, cy + h * 0.08), (cx + math.cos(a) * r, cy + h * 0.08 + math.sin(a) * r * 0.25)],
               fill=(220, 190, 110, 255), width=3)
    d.polygon([(cx - w * 0.28, cy), (cx - w * 0.18, cy - h * 0.13), (cx + w * 0.1, cy - h * 0.16),
               (cx + w * 0.3, cy - h * 0.04), (cx + w * 0.24, cy + h * 0.08), (cx - w * 0.2, cy + h * 0.09)],
              fill=(150, 145, 140, 255))


def egg_screen(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.55
    d.ellipse([cx - w * 0.3, cy - h * 0.3, cx + w * 0.3, cy + h * 0.3], fill=_ink(ink))
    d.rectangle([cx - w * 0.15, cy - h * 0.13, cx + w * 0.15, cy + h * 0.06], fill=(190, 200, 170, 255))
    for k in range(3):
        r = w * 0.035
        x = cx - w * 0.12 + k * w * 0.12
        d.ellipse([x - r, cy + h * 0.15 - r, x + r, cy + h * 0.15 + r], fill=(250, 250, 250, 255))


def furry_owl(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.58
    d.ellipse([cx - w * 0.3, cy - h * 0.3, cx + w * 0.3, cy + h * 0.3], fill=_ink(ink))
    for sx in (-1, 1):
        d.polygon([(cx + sx * w * 0.12, cy - h * 0.25), (cx + sx * w * 0.38, cy - h * 0.48), (cx + sx * w * 0.26, cy - h * 0.18)],
                  fill=_ink(ink))
        d.ellipse([cx + sx * w * 0.11 - w * 0.09, cy - h * 0.14, cx + sx * w * 0.11 + w * 0.09, cy + h * 0.0], fill=(255, 255, 255, 255))
        d.ellipse([cx + sx * w * 0.11 - w * 0.04, cy - h * 0.10, cx + sx * w * 0.11 + w * 0.04, cy - h * 0.03], fill=(20, 20, 20, 255))
    d.polygon([(cx - w * 0.05, cy + h * 0.03), (cx + w * 0.05, cy + h * 0.03), (cx, cy + h * 0.1)], fill=(250, 170, 40, 255))


def board_game(d, w, h, ink, rng):
    s = min(w, h) * 0.8
    x0, y0 = (w - s) / 2, h * 0.55 - s / 2
    d.rectangle([x0, y0, x0 + s, y0 + s], outline=_ink(ink), width=int(s * 0.04))
    n = 7
    for i in range(n):
        for j in range(n):
            if i in (0, n - 1) or j in (0, n - 1):
                c = [(220, 40, 40), (40, 120, 220), (250, 210, 40), (40, 170, 80)][(i + j) % 4]
                d.rectangle([x0 + s * i / n + 2, y0 + s * j / n + 2, x0 + s * (i + 1) / n - 2, y0 + s * (j + 1) / n - 2],
                            fill=c + (255,))


def cards(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.82
    for k in range(5):
        a = math.radians(-30 + k * 15)
        cw, ch = w * 0.26, h * 0.42
        pts = [(-cw / 2, 0), (cw / 2, 0), (cw / 2, -ch), (-cw / 2, -ch)]
        rot = [(cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)) for x, y in pts]
        d.polygon(rot, fill=(250, 245, 230, 255), outline=_ink(ink))


def bricks(d, w, h, ink, rng):
    cols = [(220, 40, 40), (40, 120, 220), (250, 210, 40), (40, 170, 80)]
    for k, (x, y, c) in enumerate([(0.15, 0.62, 0), (0.45, 0.62, 1), (0.3, 0.44, 2), (0.55, 0.44, 3)]):
        bw, bh = w * 0.3, h * 0.16
        d.rectangle([w * x, h * y, w * x + bw, h * y + bh], fill=cols[c] + (255,))
        for s in range(3):
            d.rectangle([w * x + bw * (0.1 + s * 0.3), h * y - bh * 0.25, w * x + bw * (0.3 + s * 0.3), h * y],
                        fill=cols[c] + (255,))


def ball(d, w, h, ink, rng):
    cx, cy, r = w / 2, h * 0.55, min(w, h) * 0.32
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=_ink(ink))
    d.arc([cx - r * 0.7, cy - r, cx + r * 0.7, cy + r], 90, 270, fill=(255, 255, 255, 200), width=int(r * 0.08))


def robot(d, w, h, ink, rng):
    cx = w / 2
    s = min(w, h * 0.6)
    d.rectangle([cx - s * 0.2, h * 0.12, cx + s * 0.2, h * 0.3], fill=_ink(ink))
    d.rectangle([cx - s * 0.3, h * 0.32, cx + s * 0.3, h * 0.62], fill=_ink(ink))
    for sx in (-1, 1):
        d.rectangle([cx + sx * s * 0.34 - s * 0.05, h * 0.34, cx + sx * s * 0.34 + s * 0.05, h * 0.58], fill=_ink(ink))
        d.rectangle([cx + sx * s * 0.15 - s * 0.07, h * 0.64, cx + sx * s * 0.15 + s * 0.07, h * 0.9], fill=_ink(ink))
        d.ellipse([cx + sx * s * 0.09 - s * 0.04, h * 0.18, cx + sx * s * 0.09 + s * 0.04, h * 0.24], fill=(255, 220, 80, 255))


def top_spin(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.5
    d.polygon([(cx - w * 0.35, cy - h * 0.05), (cx + w * 0.35, cy - h * 0.05), (cx, cy + h * 0.3)], fill=_ink(ink))
    d.ellipse([cx - w * 0.38, cy - h * 0.12, cx + w * 0.38, cy + h * 0.02], fill=_ink(ink))
    for k in range(3):
        d.arc([cx - w * (0.42 + k * 0.03), cy - h * 0.2, cx + w * (0.42 + k * 0.03), cy + h * 0.1], 200, 340,
              fill=_ink(ink, 150), width=3)


def scooter(d, w, h, ink, rng):
    d.line([(w * 0.2, h * 0.82), (w * 0.8, h * 0.82)], fill=_ink(ink), width=int(w * 0.05))
    d.line([(w * 0.72, h * 0.82), (w * 0.62, h * 0.2)], fill=_ink(ink), width=int(w * 0.04))
    d.line([(w * 0.5, h * 0.2), (w * 0.74, h * 0.2)], fill=_ink(ink), width=int(w * 0.04))
    for fx in (0.2, 0.78):
        r = w * 0.07
        d.ellipse([w * fx - r, h * 0.86 - r, w * fx + r, h * 0.86 + r], fill=_ink(ink))


def blob_plush(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.58
    d.ellipse([cx - w * 0.38, cy - h * 0.28, cx + w * 0.38, cy + h * 0.3], fill=_ink(ink))
    for sx in (-1, 1):
        d.ellipse([cx + sx * w * 0.13 - w * 0.04, cy - h * 0.06, cx + sx * w * 0.13 + w * 0.04, cy + h * 0.02], fill=(20, 20, 20, 255))
    d.arc([cx - w * 0.06, cy - h * 0.02, cx + w * 0.06, cy + h * 0.06], 20, 160, fill=(20, 20, 20, 255), width=3)


def sparkle(d, w, h, ink, rng):
    cx, cy = w / 2, h * 0.55
    for k in range(8):
        a = math.pi * k / 4
        r = min(w, h) * (0.38 if k % 2 == 0 else 0.2)
        d.line([(cx, cy), (cx + r * math.cos(a), cy + r * math.sin(a))], fill=_ink(ink), width=int(w * 0.04))


KEYS = [("hula", hoop), ("rubik", cube), ("slinky", coil), ("etch", sketch_screen), ("potato", potato),
        ("frisbee", disc), ("pet-rock", rock), ("tamagotchi", egg_screen), ("giga", egg_screen), ("furby", furry_owl),
        ("monopoly", board_game), ("trivial", board_game), ("candy-land", board_game), ("card", cards), ("pog", cards),
        ("uno", cards), ("lego", bricks), ("wheels", car), ("matchbox", car), ("micro-mach", car), ("scooter", scooter),
        ("beyblade", top_spin), ("robo", robot), ("transformer", robot), ("squish", blob_plush), ("beanie", plush),
        ("bear", plush), ("elmo", plush), ("cabbage", doll), ("barbie", doll), ("bratz", doll), ("lol", doll),
        ("joe", figure), ("figure", figure), ("star-wars", figure), ("turtle", figure), ("tmnt", figure),
        ("ranger", figure), ("nerf", ball), ("koosh", ball), ("labubu", plush), ("hatchimal", egg_screen)]
CATEGORY = {"doll": doll, "plush": plush, "figure": figure, "vehicle": car, "game": board_game, "puzzle": cube,
            "craze": sparkle, "electronic-toy": robot, "construction": bricks, "outdoor": ball, "craft": sparkle}


def draw(im, toy, box, ink):
    fn = next((f for k, f in KEYS if k in toy["id"]), None) or CATEGORY.get(toy.get("category"), sparkle)
    lay, d, w, h = _canvas(box)
    fn(d, w, h, ink, random.Random(toy["id"]))
    _paste(im, lay, box)
