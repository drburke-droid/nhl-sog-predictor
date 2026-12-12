"""
The cartons: each toy's box as a printed sheet (a dieline), the way a carton printer of its day would have made it.
A few spot inks on cream paperboard, a little out of register, then the wear of a season on a shop shelf: the sun
fading the front, rubbed folds, scratches, a crease, a price sticker.

Nothing is copied: no maker's logo, no real package art.  The toy's real name is set in a period typeface, and the
picture is a simple generic drawing (icons.py).

    python3 xmas_toys/carton.py                       -> out/cartons/<id>_col.png, _rgh.png, _bmp.png, layout.json
    python3 xmas_toys/carton.py --only etch-a-sketch --sheet

The sheet is laid out like a real carton blank (folds at panel edges), at PX px per metre:

        x:   [left side d][front w][right side d][back w]
        y:   [top flap d] above the front, [body h], [bottom flap d] below the front

(image rows run top to bottom).  blender/lookdev.py and build_scene.py map each face of a box onto its panel.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
sys.path.insert(0, str(ROOT))
import icons  # noqa: E402

PX = 4000                     # px per metre
BOX_W = 0.115                 # m, every box (a row's length is a count)
SIZES = {                     # category -> (height, depth) in m
    "doll": (0.27, 0.07), "plush": (0.22, 0.10), "figure": (0.22, 0.05), "vehicle": (0.15, 0.05),
    "game": (0.20, 0.06), "puzzle": (0.13, 0.11), "craze": (0.17, 0.08), "electronic-toy": (0.19, 0.09),
    "construction": (0.19, 0.08), "outdoor": (0.25, 0.05), "craft": (0.18, 0.07),
}
DEFAULT = (0.18, 0.08)

PAPER = np.array([0.93, 0.895, 0.80])        # cream paperboard
INKS = {                                       # period litho inks (sRGB 0-1)
    "key": (0.13, 0.13, 0.20), "red": (0.80, 0.13, 0.11), "yellow": (0.98, 0.80, 0.16),
    "blue": (0.16, 0.36, 0.66), "green": (0.20, 0.50, 0.30),
}
# a short generic line under each name: what the thing is, in a store clerk's words
WHAT = {
    "hula-hoop": "THE HIP-SWINGING HOOP", "barbie": "FASHION DOLL", "etch-a-sketch": "DRAWING SCREEN",
    "mr-potato-head": "FUNNY FACE KIT", "magic-8-ball": "ASK IT ANYTHING", "colorforms": "STICK-ON PLAY SET",
    "matchbox": "DIE-CAST MODEL CARS", "scrabble": "CROSSWORD GAME", "silly-putty": "BOUNCING PUTTY",
    "play-doh": "MODELING COMPOUND", "frisbee": "FLYING SAUCER", "chatter-telephone": "PULL-ALONG PHONE",
    "easy-bake-oven": "REAL BAKING OVEN", "gi-joe": "ACTION SOLDIER", "operation": "SKILL GAME",
    "twister": "PARTY GAME", "lite-brite": "PICTURES WITH LIGHT", "hot-wheels": "FAST METAL CARS",
    "lego": "BUILDING BRICKS", "nerf": "INDOOR BALL", "weebles": "WOBBLE PEOPLE", "uno": "CARD GAME",
    "baby-alive": "BABY DOLL", "connect-four": "DROP-IN GAME", "pet-rock": "TRAINED PET",
    "stretch-armstrong": "STRETCHING FIGURE", "star-wars-figures": "ACTION FIGURES", "simon": "ELECTRONIC GAME",
    "rubiks-cube": "PUZZLE CUBE", "masters-of-the-universe": "ACTION FIGURES", "my-little-pony": "PONY FRIENDS",
    "cabbage-patch-kids": "ADOPTABLE DOLL", "transformers": "CHANGING ROBOTS", "teddy-ruxpin": "STORYTELLING BEAR",
    "jenga": "STACKING GAME", "troll-dolls": "GOOD LUCK DOLL", "tmnt-figures": "ACTION FIGURES",
    "talkboy": "TAPE RECORDER", "super-soaker": "WATER BLASTER", "power-rangers": "ACTION FIGURES",
    "beanie-babies": "BEAN BAG PLUSH", "tickle-me-elmo": "GIGGLING PLUSH", "tamagotchi": "VIRTUAL PET",
    "furby": "TALKING FRIEND", "pokemon-cards": "TRADING CARDS",
}
CATEGORY_WHAT = {"doll": "DOLL", "plush": "PLUSH FRIEND", "figure": "ACTION FIGURE", "vehicle": "TOY CAR",
                 "game": "FAMILY GAME", "puzzle": "PUZZLE", "craze": "NOVELTY", "electronic-toy": "ELECTRONIC TOY",
                 "construction": "BUILDING SET", "outdoor": "OUTDOOR FUN", "craft": "CRAFT SET"}


def era_fonts(year):
    """(name face, small face, script face) for the year the box was printed."""
    if year < 1958:
        return ["Bevan.ttf", "Rye.ttf", "Ultra.ttf"], "Oswald.ttf", "Lobster.ttf"
    if year < 1966:
        return ["Ultra.ttf", "BowlbyOneSC.ttf", "Fascinate.ttf", "Bevan.ttf"], "Oswald.ttf", "Yesteryear.ttf"
    if year < 1976:
        return ["Shrikhand.ttf", "Chango.ttf", "Righteous.ttf"], "Oswald.ttf", "OleoScript.ttf"
    if year < 1990:
        return ["TitanOne.ttf", "Chango.ttf", "BowlbyOneSC.ttf"], "Oswald.ttf", "Damion.ttf"
    return ["LuckiestGuy.ttf", "TitanOne.ttf", "AbrilFatface.ttf"], "Oswald.ttf", "Damion.ttf"


def F(name, size):
    return ImageFont.truetype(str(ROOT / "fonts" / name), max(6, int(size)))


def fit(text, face, size, width, height=None):
    d = ImageDraw.Draw(Image.new("L", (4, 4)))
    while size > 8:
        f = F(face, size)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        if r - l <= width and (height is None or b - t <= height):
            return f
        size *= 0.94
    return F(face, 8)


def wrap(text, face, size, width, height):
    """One or two lines, whichever sets the name biggest."""
    f1 = fit(text, face, size, width, height)
    words = text.split()
    if len(words) < 2:
        return [text], f1
    best = None
    for k in range(1, len(words)):
        a, b = " ".join(words[:k]), " ".join(words[k:])
        f = fit(max(a, b, key=len), face, size, width, height * 0.48)
        if best is None or f.size > best[1].size:
            best = ([a, b], f)
    return (best if best[1].size > f1.size * 1.15 else ([text], f1))


class Sheet:
    """A carton blank: one 8-bit plate per ink, drawn in, then printed."""

    def __init__(self, w, h, d, rng):
        self.w, self.h, self.d = w, h, d
        self.pw, self.ph, self.pd = (int(round(v * PX)) for v in (w, h, d))
        self.W = 2 * (self.pw + self.pd)
        self.H = self.ph + 2 * self.pd
        self.rng = rng
        self.plates = {}       # name -> (Image L, rgb)
        self.order = []

    def ink(self, name, rgb):
        if name not in self.plates:
            self.plates[name] = Image.new("L", (self.W, self.H), 0)
            self.order.append(name)
        self.__dict__.setdefault("rgbs", {})[name] = rgb
        return ImageDraw.Draw(self.plates[name])

    # panel rectangles in sheet px: (x0, y0, x1, y1)
    def panel(self, which):
        pw, ph, pd = self.pw, self.ph, self.pd
        return {"left": (0, pd, pd, pd + ph), "front": (pd, pd, pd + pw, pd + ph),
                "right": (pd + pw, pd, 2 * pd + pw, pd + ph), "back": (2 * pd + pw, pd, self.W, pd + ph),
                "top": (pd, 0, pd + pw, pd), "bottom": (pd, pd + ph, pd + pw, self.H)}[which]

    def knock(self, shape_fn, keep=()):
        """Draw a shape as 0 into every plate except keep (a knock-out, as printers did)."""
        for n, im in self.plates.items():
            if n not in keep:
                shape_fn(ImageDraw.Draw(im), 0)


def halftone(mask, tint, period, angle):
    """mask (L image) printed as a dot screen of the given tint (0-1)."""
    W, H = mask.size
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = math.radians(angle)
    u = (xx * math.cos(a) + yy * math.sin(a)) / period
    v = (-xx * math.sin(a) + yy * math.cos(a)) / period
    du, dv = u - np.round(u), v - np.round(v)
    r = np.sqrt(du * du + dv * dv)
    dot = (r < math.sqrt(tint / math.pi)).astype(np.float32)
    return Image.fromarray((np.asarray(mask, np.float32) * dot).astype(np.uint8))


def noise(W, H, cell, rng, octaves=3):
    """Smooth value noise in 0..1, cell = feature size in px."""
    out = np.zeros((H, W), np.float32)
    amp, tot = 1.0, 0.0
    for _ in range(octaves):
        gw, gh = max(2, int(W / cell) + 2), max(2, int(H / cell) + 2)
        g = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8))
        out += amp * np.asarray(g.resize((W, H), Image.BICUBIC), np.float32) / 255
        tot += amp
        amp *= 0.5
        cell /= 2.2
    return out / tot


def design(sh, toy):
    """Draw the toy's carton into the sheet's ink plates."""
    rng = sh.rng
    year = toy.get("launch", 1960)
    names, small, script = era_fonts(year)
    face = names[rng.randrange(len(names))]
    col = tuple(c / 255 for c in toy["colour"])
    dark = sum(toy["colour"]) < 420
    accent = "yellow" if (col[0] < 0.7 or col[1] > 0.6) else "red"
    if accent == "yellow" and col[1] > 0.7 and col[0] > 0.8:
        accent = "red"
    shadow = "key"
    G = sh.ink("ground", col)
    A = sh.ink(accent, INKS[accent])
    K = sh.ink("key", INKS["key"])
    R = sh.ink("red", INKS["red"]) if accent != "red" else A
    x0, y0, x1, y1 = sh.panel("front")
    pw, ph = x1 - x0, y1 - y0
    m = int(pw * 0.06)
    style = rng.choice(["ground", "ground", "split", "band"]) if year < 1990 else "ground"
    name = toy["name"].upper()
    what = WHAT.get(toy["id"], CATEGORY_WHAT.get(toy.get("category"), "TOY"))
    code = f"No. {rng.randrange(100, 999)}"

    # the ground: every panel but the bottom flap
    for p in ("left", "front", "right", "back", "top"):
        G.rectangle(sh.panel(p), fill=255)

    # --- front ---
    band = (x0 + m, y0 + m, x1 - m, y0 + int(ph * 0.30))
    if style == "paper":                      # cream front inside a ground-colour frame
        sh.knock(lambda d, v: d.rectangle((x0 + m, y0 + m, x1 - m, y1 - m), fill=v))
        name_ink, name_shadow, pic_ink = "ground", "key", "key"
    elif style == "split":                    # a diagonal of accent across the lower front
        A.polygon([(x0, y1 - int(ph * 0.55)), (x1, y1 - int(ph * 0.30)), (x1, y1), (x0, y1)], fill=255)
        sh.knock(lambda d, v: d.polygon([(x0, y1 - int(ph * 0.55)), (x1, y1 - int(ph * 0.30)), (x1, y1), (x0, y1)],
                                        fill=v), keep=(accent,))
        name_ink, name_shadow, pic_ink = "paper", "key", "key"
    elif style == "ground":                   # the name knocked out of the ground colour, cream with a shadow
        name_ink, name_shadow, pic_ink = "paper", "key", ("paper" if dark else "key")
    else:                                     # a cream band for the name, the picture on the ground
        sh.knock(lambda d, v: d.rectangle(band, fill=v))
        name_ink, name_shadow, pic_ink = "ground", "key", ("paper" if dark else "key")
    if style == "band" and dark:
        name_ink = "key" if not dark else "ground"

    # the name, in its face, with an offset shadow in the key ink (the period look)
    nb = band if style == "band" else (x0 + m, y0 + m, x1 - m, y0 + int(ph * 0.30))
    lines, f = wrap(name, face, (nb[3] - nb[1]) * 0.62, (nb[2] - nb[0]) * 0.90, (nb[3] - nb[1]) * 0.80)
    lh = f.size * 1.02
    cy = (nb[1] + nb[3]) / 2 - lh * (len(lines) - 1) / 2
    off = max(2, int(f.size * 0.06))
    for i, line in enumerate(lines):
        pos = ((nb[0] + nb[2]) / 2, cy + i * lh)
        sp = (pos[0] + off, pos[1] + off)
        if name_ink == "paper":
            sh.knock(lambda d, v, s=sp, t=line: d.text(s, t, font=f, fill=v, anchor="mm"))
            ImageDraw.Draw(sh.plates[name_shadow]).text(sp, line, font=f, fill=255, anchor="mm")
            sh.knock(lambda d, v, s=pos, t=line: d.text(s, t, font=f, fill=v, anchor="mm"))
        else:
            ImageDraw.Draw(sh.plates[name_shadow]).text(sp, line, font=f, fill=255, anchor="mm")
            sh.knock(lambda d, v, s=pos, t=line: d.text(s, t, font=f, fill=v, anchor="mm"), keep=(name_ink,))
            ImageDraw.Draw(sh.plates[name_ink]).text(pos, line, font=f, fill=255, anchor="mm")
    # what it is, small, under the band
    fw = fit(what, small, ph * 0.045, pw * 0.86)
    wy = nb[3] + fw.size * 0.9
    if style in ("band", "ground") and not dark:
        K.text(((x0 + x1) / 2, wy), what, font=fw, fill=255, anchor="mm")
    else:
        sh.knock(lambda d, v: d.text(((x0 + x1) / 2, wy), what, font=fw, fill=v, anchor="mm"))

    # the picture: a Ben-Day spot behind, the drawing in one ink
    pic = (x0 + m * 2, int(wy + fw.size), x1 - m * 2, y1 - int(ph * 0.12))
    pcx, pcy = (pic[0] + pic[2]) / 2, (pic[1] + pic[3]) / 2
    rr = min(pic[2] - pic[0], pic[3] - pic[1]) * 0.48
    spot = Image.new("L", (sh.W, sh.H), 0)
    ImageDraw.Draw(spot).ellipse((pcx - rr, pcy - rr, pcx + rr, pcy + rr), fill=255)
    ht = halftone(spot, 0.35, period=max(5, pw / 46), angle=45)
    sh.plates[accent].paste(255, (0, 0), ht) if style != "split" else None
    lay = Image.new("RGB", (sh.W, sh.H), (255, 255, 255))
    icons.draw(lay, toy, pic, (0, 0, 0))
    pm = Image.eval(lay.convert("L"), lambda v: 255 - v)
    if pic_ink == "paper":
        for n, im in sh.plates.items():
            im.paste(0, (0, 0), pm)
    else:
        sh.plates[pic_ink].paste(255, (0, 0), pm)

    # starburst: NEW! and the year it came out
    r = pw * 0.17
    cx, cy2 = x1 - r * 1.05, y1 - int(ph * 0.075) - r * 1.05
    pts = [(cx + (r if i % 2 == 0 else r * 0.70) * math.cos(math.pi * i / 13),
            cy2 + (r if i % 2 == 0 else r * 0.70) * math.sin(math.pi * i / 13)) for i in range(26)]
    star_ink = "yellow" if accent == "yellow" else "red"
    sh.knock(lambda d, v: d.polygon(pts, fill=v), keep=(star_ink,))
    ImageDraw.Draw(sh.plates[star_ink]).polygon(pts, fill=255)
    txt_ink = "red" if star_ink == "yellow" else "paper"
    fN = F("Oswald.ttf", r * 0.52)
    fY = F("Oswald.ttf", r * 0.40)
    if txt_ink == "paper":
        sh.knock(lambda d, v: d.text((cx, cy2 - r * 0.16), "NEW!", font=fN, fill=v, anchor="mm"))
        sh.knock(lambda d, v: d.text((cx, cy2 + r * 0.30), str(year), font=fY, fill=v, anchor="mm"))
    else:
        R.text((cx, cy2 - r * 0.16), "NEW!", font=fN, fill=255, anchor="mm")
        K.text((cx, cy2 + r * 0.30), str(year), font=fY, fill=255, anchor="mm")

    # foot line: ages and stock number, knocked out of a key strip
    fy0 = y1 - int(ph * 0.075)
    K.rectangle((x0, fy0, x1, y1), fill=255)
    sh.knock(lambda d, v: d.rectangle((x0, fy0, x1, y1), fill=v), keep=("key",))
    ff = fit("AGES 6 AND UP   No. 999", "Oswald.ttf", (y1 - fy0) * 0.5, pw - 2 * m)
    ages = f"AGES {rng.choice([3, 4, 5, 6])} TO {rng.choice([10, 12, 14, 99])}".replace("TO 99", "AND UP")
    sh.knock(lambda d, v: d.text((x0 + m, (fy0 + y1) / 2), ages, font=ff, fill=v, anchor="lm"))
    sh.knock(lambda d, v: d.text((x1 - m, (fy0 + y1) / 2), code, font=ff, fill=v, anchor="rm"))

    # --- sides: the name running up, knocked out of the ground ---
    for p in ("left", "right"):
        sx0, sy0, sx1, sy1 = sh.panel(p)
        tw, th = sy1 - sy0, sx1 - sx0
        lay = Image.new("L", (tw, th), 0)
        fs = fit(name, face, th * 0.55, tw * 0.80)
        ImageDraw.Draw(lay).text((tw / 2, th / 2), name, font=fs, fill=255, anchor="mm")
        lay = lay.rotate(90 if p == "left" else -90, expand=True)
        for n, im in sh.plates.items():
            im.paste(0, (sx0, sy0), lay)
        ks = Image.new("L", lay.size, 0)
        ks.paste(lay, (max(1, int(fs.size * 0.05)), max(1, int(fs.size * 0.05))))
        sh.plates["key"].paste(255, (sx0, sy0), Image.composite(ks, Image.new("L", ks.size, 0),
                                                                 Image.eval(lay, lambda v: 255 - v)))
        ImageDraw.Draw(sh.plates[accent]).rectangle((sx0, sy1 - int(ph * 0.075), sx1, sy1), fill=255)
    # --- top flap: name small; back: a cream panel of tiny type ---
    tx0, ty0, tx1, ty1 = sh.panel("top")
    ft = fit(name, face, (ty1 - ty0) * 0.5, (tx1 - tx0) * 0.8)
    sh.knock(lambda d, v: d.text(((tx0 + tx1) / 2, (ty0 + ty1) / 2), name, font=ft, fill=v, anchor="mm"))
    bx0, by0, bx1, by1 = sh.panel("back")
    sh.knock(lambda d, v: d.rectangle((bx0 + m, by0 + m, bx1 - m, by1 - m), fill=v))
    fb = F("Oswald.ttf", pw * 0.05)
    yy = by0 + m * 2
    K.text(((bx0 + bx1) / 2, yy + fb.size), name, font=fit(name, face, pw * 0.10, pw * 0.7), fill=255, anchor="mm")
    yy += fb.size * 3
    while yy < by1 - m * 3:
        ln = rng.uniform(0.55, 0.86) * (bx1 - bx0 - 4 * m)
        K.rectangle((bx0 + 2 * m, yy, bx0 + 2 * m + ln, yy + fb.size * 0.28), fill=170)
        yy += fb.size * 0.62
    xb0, yb0, xb1, yb1 = sh.panel("bottom")
    K.text(((xb0 + xb1) / 2, (yb0 + yb1) / 2), "MADE IN U.S.A.", font=F("Oswald.ttf", (yb1 - yb0) * 0.22),
           fill=255, anchor="mm")
    return accent


def press(sh, toy, wear=1.0, age=1.0):
    """Print the plates onto paperboard, then age it: returns (colour, roughness, bump) images."""
    rng = np.random.default_rng(abs(hash(toy["id"])) % (2 ** 32))
    W, H = sh.W, sh.H
    nz = lambda cell, oct=3: noise(W, H, cell, rng, oct)                      # noqa: E731
    fibre = np.asarray(Image.fromarray((rng.random((H, W)) * 255).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255
    paper = PAPER[None, None, :] * (0.965 + 0.07 * fibre[..., None]) * (0.97 + 0.05 * nz(60)[..., None])
    out = paper.copy()
    inked = np.zeros((H, W), np.float32)
    for name in sh.order:
        im = sh.plates[name]
        dx, dy = rng.integers(-3, 4), rng.integers(-3, 4)                     # out of register
        m = np.asarray(im.filter(ImageFilter.GaussianBlur(0.6)), np.float32) / 255
        m = np.roll(m, (int(dy), int(dx)), axis=(0, 1))
        m *= 0.90 + 0.10 * nz(25)                                             # ink laid down unevenly
        ink = np.array(sh.rgbs[name])
        out *= 1 - m[..., None] * (1 - ink[None, None, :])
        inked = np.maximum(inked, m)
    # the sun on the front, the years on all of it
    fx0, fy0, fx1, fy1 = sh.panel("front")
    fade = np.full((H, W), 0.04 * age, np.float32)
    fade[fy0:fy1, fx0:fx1] = 0.09 * age
    fade *= 0.8 + 0.4 * nz(200)
    grey = out.mean(axis=2, keepdims=True)
    out = out * (1 - fade[..., None]) + (0.5 * out + 0.5 * grey) * np.array([1.02, 0.99, 0.90]) * fade[..., None]
    out *= np.array([1.0, 0.985, 0.94]) ** age
    # rubbed edges along every fold, scratches, a crease, a stain or two
    rub = np.zeros((H, W), np.float32)
    folds_x = [sh.pd, sh.pd + sh.pw, 2 * sh.pd + sh.pw]
    folds_y = [sh.pd, sh.pd + sh.ph]
    band = max(2, int(0.0012 * PX))
    ragged = nz(14, 2)
    for x in folds_x:
        rub[:, max(0, x - band):x + band] = 1
    for y in folds_y:
        rub[max(0, y - band):y + band, :] = 1
    rub[:, :band] = 1
    rub[:, W - band:] = 1
    rub[:band, :] = 1
    rub[H - band:, :] = 1
    rub = np.asarray(Image.fromarray((rub * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(band * 0.8)),
                     np.float32) / 255
    corner = np.zeros((H, W), np.float32)
    cr = int(0.012 * PX)
    yy, xx = np.mgrid[0:H, 0:W]
    for x in [0] + folds_x + [W]:
        for y in [0] + folds_y + [H]:
            x0_, x1_, y0_, y1_ = max(0, x - cr), min(W, x + cr), max(0, y - cr), min(H, y + cr)
            dd = np.hypot(xx[y0_:y1_, x0_:x1_] - x, yy[y0_:y1_, x0_:x1_] - y) / cr
            corner[y0_:y1_, x0_:x1_] = np.maximum(corner[y0_:y1_, x0_:x1_], 1 - dd)
    rub = np.clip((rub * (0.55 + 0.9 * corner) * ragged * 1.6 - (0.95 - 0.35 * wear)) * 5, 0, 1)
    scr = Image.new("L", (W, H), 0)
    ds = ImageDraw.Draw(scr)
    pyr = random.Random(toy["id"] + "scratch")
    for _ in range(int(30 * wear)):
        x, y = pyr.uniform(0, W), pyr.uniform(0, H)
        a = pyr.uniform(0, math.pi)
        ln = pyr.uniform(0.004, 0.03) * PX
        ds.line((x, y, x + ln * math.cos(a), y + ln * math.sin(a)), fill=pyr.randint(70, 200), width=1)
    scr = np.asarray(scr.filter(ImageFilter.GaussianBlur(0.5)), np.float32) / 255
    crease = Image.new("L", (W, H), 0)
    dc = ImageDraw.Draw(crease)
    if pyr.random() < 0.6 * wear:
        px0, py0, px1, py1 = sh.panel(pyr.choice(["front", "left", "right"]))
        cx, cy = pyr.uniform(px0, px1), pyr.uniform(py0, py1)
        a = pyr.uniform(0, math.pi)
        ln = pyr.uniform(0.02, 0.06) * PX
        dc.line((cx - ln * math.cos(a), cy - ln * math.sin(a), cx + ln * math.cos(a), cy + ln * math.sin(a)),
                fill=255, width=2)
    crease = np.asarray(crease.filter(ImageFilter.GaussianBlur(1.5)), np.float32) / 255
    worn = np.clip(rub + scr * 0.8 + crease * 0.5, 0, 1)
    under = paper * np.array([0.97, 0.96, 0.95])                              # the ink rubbed through to paper
    out = out * (1 - worn[..., None] * inked[..., None]) + under * (worn * inked)[..., None]
    stains = np.clip((nz(90, 2) - (0.80 + 0.12 * (1 - age))) * 6, 0, 1) * 0.12 * age
    out *= 1 - stains[..., None] * np.array([0.1, 0.35, 0.8])
    # the price, stamped on a gummed sticker on the front's top corner
    rough = 0.66 - 0.16 * inked + 0.10 * worn + 0.04 * nz(40)
    bump = 0.5 + 0.10 * (fibre - 0.5) - 0.35 * scr - 0.45 * crease + 0.05 * (nz(30) - 0.5)
    col = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    st = sticker(toy, pyr)
    sx = int(fx0 + sh.pw * pyr.uniform(0.05, 0.12))
    sy = int(fy1 - sh.ph * 0.075 - st.height - sh.ph * pyr.uniform(0.01, 0.05))
    col.paste(st, (sx, sy), st)
    a = np.asarray(st.split()[3], np.float32) / 255
    h_, w_ = a.shape
    rough[sy:sy + h_, sx:sx + w_] = rough[sy:sy + h_, sx:sx + w_] * (1 - a) + 0.45 * a
    bump[sy:sy + h_, sx:sx + w_] += 0.10 * a
    rgh = Image.fromarray((np.clip(rough, 0, 1) * 255).astype(np.uint8))
    bmp = Image.fromarray((np.clip(bump, 0, 1) * 255).astype(np.uint8))
    return col, rgh, bmp


PRICES = [(1900, 0.98), (1956, 1.49), (1960, 1.98), (1965, 2.98), (1970, 3.98), (1976, 4.99), (1980, 6.99),
          (1986, 9.99), (1992, 14.99), (1998, 19.99), (2005, 24.99), (2012, 29.99), (2020, 39.99)]


def sticker(toy, pyr):
    """A small gummed price ticket, stamped, slightly crooked."""
    w, h = int(0.024 * PX), int(0.015 * PX)
    price = [p for y, p in PRICES if y <= toy.get("launch", 1960)][-1] * pyr.choice([0.8, 1.0, 1.0, 1.25])
    price = math.floor(price) + (0.98 if toy.get("launch", 1960) < 1975 else 0.99)
    im = Image.new("RGBA", (w, h), (246, 240, 225, 255))
    d = ImageDraw.Draw(im)
    d.rectangle((2, 2, w - 3, h - 3), outline=(190, 60, 60, 255), width=2)
    f = F("SpecialElite.ttf", h * 0.55)
    d.text((w / 2, h * 0.52), f"${price:.2f}", font=f, fill=(170, 40, 50, 255), anchor="mm")
    im = im.rotate(pyr.uniform(-6, 6), resample=Image.BICUBIC, expand=True)
    return im


def make(toy, outdir, wear=1.0, age=1.0):
    hgt, dep = SIZES.get(toy.get("category"), DEFAULT)
    sh = Sheet(BOX_W, hgt, dep, random.Random(toy["id"]))
    design(sh, toy)
    col, rgh, bmp = press(sh, toy, wear, age)
    col.save(outdir / f"{toy['id']}_col.png")
    rgh.save(outdir / f"{toy['id']}_rgh.png")
    bmp.save(outdir / f"{toy['id']}_bmp.png")
    return {"w": BOX_W, "h": hgt, "d": dep, "px": PX, "W": sh.W, "H": sh.H}


# ---------------------------------------------------------------- the shop's other printed things

# the look test's rows: Christmas 1960, top shelf first (toy, boxes on the shelf, units the card says)
PROOF_ROWS = [("hula-hoop", 13, "99,580,757"), ("mr-potato-head", 9, "11,494,940"), ("play-doh", 8, "9,870,000"),
              ("silly-putty", 7, "8,150,000"), ("matchbox", 6, "6,420,000"), ("scrabble", 5, "4,960,000"),
              ("barbie", 3, "1,828,593"), ("etch-a-sketch", 1, "588,185")]
CARD_PX = 2500


def letterpress(W, H, draw, seed):
    """Card stock printed by letterpress: returns (colour, bump).  draw(d_red, d_black) draws the type."""
    rng = np.random.default_rng(seed)
    red = Image.new("L", (W, H), 0)
    blk = Image.new("L", (W, H), 0)
    draw(ImageDraw.Draw(red), ImageDraw.Draw(blk))
    fibre = np.asarray(Image.fromarray((rng.random((H, W)) * 255).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
    stock = np.array([0.95, 0.93, 0.86]) * (0.97 + 0.05 * fibre[..., None]) * (0.97 + 0.04 * noise(W, H, 50, rng)[..., None])
    out = stock.copy()
    press_ = np.zeros((H, W), np.float32)
    for im, ink, dx in ((red, (0.72, 0.10, 0.10), 1), (blk, (0.10, 0.09, 0.09), 0)):
        m = np.asarray(im.filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255
        m = np.roll(m, dx, axis=1)
        m *= 0.82 + 0.18 * noise(W, H, 6, rng, 2)                      # starved ink in the middle of strokes
        out *= 1 - m[..., None] * (1 - np.array(ink)[None, None, :])
        press_ = np.maximum(press_, m)
    out *= np.array([1.0, 0.99, 0.95])
    bump = 0.5 + 0.08 * (fibre - 0.5) - 0.25 * np.asarray(Image.fromarray((press_ * 255).astype(np.uint8))
                                                           .filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
    return (Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8)),
            Image.fromarray((np.clip(bump, 0, 1) * 255).astype(np.uint8)))


def shelf_card(name, count, path):
    """The card at a row's end: the toy's name and how many have been sold, on a little brass easel."""
    W, H = int(0.24 * CARD_PX), int(0.16 * CARD_PX)

    def draw(dr, db):
        m = int(W * 0.035)
        dr.rectangle((m, m, W - m, H - m), outline=255, width=max(2, W // 160))
        dr.rectangle((m + 7, m + 7, W - m - 7, H - m - 7), outline=255, width=1)
        f = fit(name, "Bevan.ttf", H * 0.22, W * 0.82)
        db.text((W / 2, H * 0.32), name, font=f, fill=255, anchor="mm")
        fc = fit(count, "Oswald.ttf", H * 0.28, W * 0.80)
        dr.text((W / 2, H * 0.63), count, font=fc, fill=255, anchor="mm")
        db.text((W / 2, H * 0.84), "SOLD", font=F("Oswald.ttf", H * 0.09), fill=255, anchor="mm")
    col, bmp = letterpress(W, H, draw, abs(hash(name)) % 2 ** 32)
    col.save(path.with_name(path.stem + "_col.png"))
    bmp.save(path.with_name(path.stem + "_bmp.png"))


def race_card(name, path):
    """The race's shelf card: the toy's name printed, a blank where the scene sets the money spent in red type
    (a live text object), and SPENT under it."""
    W, H = int(0.24 * CARD_PX), int(0.16 * CARD_PX)

    def draw(dr, db):
        m = int(W * 0.035)
        dr.rectangle((m, m, W - m, H - m), outline=255, width=max(2, W // 160))
        dr.rectangle((m + 7, m + 7, W - m - 7, H - m - 7), outline=255, width=1)
        f = fit(name, "Bevan.ttf", H * 0.20, W * 0.82)
        db.text((W / 2, H * 0.30), name, font=f, fill=255, anchor="mm")
        db.text((W / 2, H * 0.85), "SPENT", font=F("Oswald.ttf", H * 0.085), fill=255, anchor="mm")
    col, bmp = letterpress(W, H, draw, abs(hash(name)) % 2 ** 32)
    col.save(path.with_name(path.stem + "_col.png"))
    bmp.save(path.with_name(path.stem + "_bmp.png"))


def year_card(path):
    """The card on the display table: "Christmas" in script over a blank where the scene sets the year."""
    W, H = int(0.20 * CARD_PX), int(0.13 * CARD_PX)

    def draw(dr, db):
        m = int(W * 0.04)
        db.rectangle((m, m, W - m, H - m), outline=255, width=max(2, W // 150))
        f = fit("Christmas", "Lobster.ttf", H * 0.32, W * 0.78)
        dr.text((W / 2, H * 0.30), "Christmas", font=f, fill=255, anchor="mm")
    col, bmp = letterpress(W, H, draw, 1225)
    col.save(path.with_name(path.stem + "_col.png"))
    bmp.save(path.with_name(path.stem + "_bmp.png"))


def race_extras(outdir, toys):
    for k, t in toys.items():
        race_card(t["name"], outdir / f"rcard_{k}.png")
    year_card(outdir / "year_card.png")


def screen_drawing(path):
    """The drawing toy's grey screen with a picture done in one unbroken line, as those pictures are."""
    W, H = int(0.165 * PX), int(0.115 * PX)
    rng = np.random.default_rng(7)
    g = np.full((H, W), 0.62, np.float32) * (0.97 + 0.05 * noise(W, H, 30, rng))
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    s = W / 100
    pts = [(8, 92), (8, 70), (22, 70), (22, 50), (36, 50), (36, 30), (50, 30), (50, 12),   # stairs up
           (50, 30), (60, 30), (60, 50), (60, 62), (66, 56), (72, 50), (78, 44), (84, 50), (90, 56), (96, 62),
           (66, 56), (66, 92), (90, 92), (90, 56), (90, 92), (82, 92), (82, 76), (76, 76), (76, 92), (8, 92)]
    d.line([(x * s, y * H / 100) for x, y in pts], fill=255, width=max(2, int(0.0006 * PX)), joint="curve")
    d.line([(86 * s, 47 * H / 100), (86 * s, 38 * H / 100), (89 * s, 38 * H / 100), (89 * s, 52 * H / 100)],
           fill=255, width=max(2, int(0.0006 * PX)))
    m = np.asarray(im.filter(ImageFilter.GaussianBlur(0.8)), np.float32) / 255
    g = g * (1 - 0.72 * m)
    rgb = np.stack([g * 0.99, g * 0.99, g * 1.0], -1)
    Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(path)


def show_card(lines, path, w=0.56, h=0.76):
    """A store show card, hand-lettered by the display department: brush script and block letters, holly."""
    W, H = int(w * CARD_PX), int(h * CARD_PX)

    def draw(dr, db):
        m = int(W * 0.05)
        dr.rectangle((m, m, W - m, H - m), outline=255, width=max(3, W // 90))
        dr.rectangle((m + 14, m + 14, W - m - 14, H - m - 14), outline=255, width=2)
        y = H / 2 - sum(sz * 1.3 for _, _, sz, _ in lines) * H / 2 + lines[0][2] * H * 0.6
        for text, face, size, ink in lines:
            f = fit(text, face, H * size, W * 0.80)
            (dr if ink == "red" else db).text((W / 2, y), text, font=f, fill=255, anchor="mm")
            y += H * size * 1.3
    col, bmp = letterpress(W, H, draw, abs(hash(path.name)) % 2 ** 32)
    col.save(path.with_name(path.stem + "_col.png"))
    bmp.save(path.with_name(path.stem + "_bmp.png"))


def proof_extras(outdir):
    show_card([("Toyland", "Lobster.ttf", 0.20, "red"), ("SANTA IS HERE", "Oswald.ttf", 0.08, "black"),
               ("every afternoon", "Yesteryear.ttf", 0.07, "red"), ("FIFTH FLOOR", "Bevan.ttf", 0.08, "black")],
              outdir / "show_santa.png")
    show_card([("Gifts", "Lobster.ttf", 0.18, "red"), ("FOR EVERY", "Oswald.ttf", 0.08, "black"),
               ("Boy & Girl", "Yesteryear.ttf", 0.10, "red"), ("LAY-AWAY NOW", "Bevan.ttf", 0.07, "black")],
              outdir / "show_gifts.png")
    rows = []
    for tid, n, count in PROOF_ROWS:
        shelf_card(tid.replace("-", " ").upper() if tid not in NAMES else NAMES[tid], count, outdir / f"card_{tid}.png")
        rows.append({"id": tid, "boxes": n, "count": count})
    screen_drawing(outdir / "screen.png")
    (outdir / "proof.json").write_text(json.dumps({"rows": rows, "hero": "etch-a-sketch", "year": 1960}, indent=1))


NAMES = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--sheet", action="store_true", help="also write a contact sheet of the fronts")
    ap.add_argument("--proof", action="store_true", help="the look test's shelf cards and screen")
    ap.add_argument("--race", action="store_true", help="the race's shelf cards and year card")
    a = ap.parse_args()
    data = json.loads((OUT / "toys.json").read_text())
    meta = {}
    mp = ROOT / "research" / "toys_meta.csv"
    if mp.exists():
        import csv
        for r in csv.DictReader(mp.open()):
            meta[r["toy_id"]] = r
    toys = {t["id"]: t for t in data["toys"]}
    for k, r in meta.items():                     # toys not (yet) in the race still get a box
        toys.setdefault(k, {"id": k, "name": r["name"], "launch": int(r["launch"]), "category": r["category"],
                            "colour": [int(v) for v in r["colour"].split()]})
    NAMES.update({k: t["name"] for k, t in toys.items()})
    if a.proof:
        (OUT / "cartons").mkdir(parents=True, exist_ok=True)
        proof_extras(OUT / "cartons")
        print("proof extras in out/cartons/")
        return
    if a.race:
        (OUT / "cartons").mkdir(parents=True, exist_ok=True)
        race_extras(OUT / "cartons", {k: toys[k] for k in toys if k in {t["id"] for t in data["toys"]}})
        proof_extras(OUT / "cartons")
        print("race cards in out/cartons/")
        return
    only = [s for s in a.only.split(",") if s]
    outdir = OUT / "cartons"
    outdir.mkdir(parents=True, exist_ok=True)
    lay_path = outdir / "layout.json"
    layout = json.loads(lay_path.read_text()) if lay_path.exists() else {}
    for k, t in sorted(toys.items()):
        if only and k not in only:
            continue
        layout[k] = make(t, outdir)
        print(k, layout[k]["W"], "x", layout[k]["H"])
    lay_path.write_text(json.dumps(layout, indent=1))
    if a.sheet:
        fronts = []
        for k in (only or sorted(layout)):
            L = layout[k]
            im = Image.open(outdir / f"{k}_col.png")
            pd, pw, ph = (int(round(L[v] * PX)) for v in ("d", "w", "h"))
            fronts.append(im.crop((0, 0, 2 * pd + pw, ph + 2 * pd)))
        hmax = max(f.height for f in fronts)
        sheet = Image.new("RGB", (sum(f.width + 20 for f in fronts), hmax), (60, 50, 45))
        x = 0
        for f in fronts:
            sheet.paste(f, (x, 0))
            x += f.width + 20
        sheet.thumbnail((2400, 1400))
        sheet.save(OUT / "cartons_sheet.png")
        print("sheet:", OUT / "cartons_sheet.png")


if __name__ == "__main__":
    main()
