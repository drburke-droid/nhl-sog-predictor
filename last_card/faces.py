"""
The textures the scene needs for its cards and its money:

    out/faces/<id>.png          each card's face, 400 x 560: the real scan from faces_in/<id>.(jpg|png|webp) when
                                there is one (cropped to the card and straightened by eye beforehand), otherwise
                                the card drawn: its era's layout, its player a pictogram of their sport, the marks of
                                its kind (foil, refractor, serial, patch, autograph). --draft marks the drawn ones
                                NO SCAN YET.
    out/faces_wanted.csv        the drawn cards, most important first (finale, beats, value)
    out/tents/<id>.png          the price tent that pops up when the card drops out: its price in marker on a
                                fluorescent card-show sticker
    out/assets/bill_top.png     the top bill of a stack: a plain green note with "100" in its corners. Not a
                                copy of real currency: the film never needs one, and should not show one.

    python last_card/faces.py
"""
import argparse
import csv
import json
import math
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FONTS = ROOT / "fonts"
W, H = 400, 560

DRAFT = False          # --draft: mark the illustrated cards NO SCAN YET
DETAIL = {r["id"]: r.get("sport_detail", "") for r in csv.DictReader(open(OUT / "cards.csv", newline="", encoding="utf-8"))} \
    if (OUT / "cards.csv").exists() else {}
SPORT_COLOURS = {"baseball": (178, 34, 34), "basketball": (224, 110, 20), "football": (34, 94, 52),
                 "hockey": (24, 66, 150), "soccer": (20, 120, 110), "other": (110, 60, 140)}


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def fit(draw, text, name, size, width):
    f = font(name, size)
    while draw.textlength(text, font=f) > width and size > 10:
        size -= 2
        f = font(name, size)
    return f


# ---------------------------------------------------------------- the illustrated cards

# Pictograms in the manner of the 1972 Munich Olympic signs: a round head and limbs drawn as thick strokes with
# round ends.  Each pose is joints in a unit box (x right, y down) and the strokes between them; props are
# drawn with the figure.  The figure faces left; it is mirrored for some cards.
POSES = {
    "batter": {
        "head": (0.52, 0.19), "neck": (0.52, 0.30), "hip": (0.50, 0.56),
        "limbs": [("neck", (0.42, 0.37), (0.61, 0.27)), ("neck", (0.65, 0.40), (0.61, 0.27)),
                  ("hip", (0.38, 0.71), (0.29, 0.91)), ("hip", (0.61, 0.73), (0.67, 0.91))],
        "props": [("bat", (0.61, 0.27), (0.84, 0.04))]},
    "pitcher": {
        "head": (0.44, 0.22), "neck": (0.47, 0.32), "hip": (0.53, 0.56),
        "limbs": [("neck", (0.67, 0.25), (0.80, 0.13)), ("neck", (0.32, 0.37), (0.21, 0.44)),
                  ("hip", (0.33, 0.67), (0.21, 0.88)), ("hip", (0.67, 0.72), (0.80, 0.86))],
        "props": [("ball", (0.82, 0.11), 0.035)]},
    "shooter": {
        "head": (0.50, 0.25), "neck": (0.50, 0.35), "hip": (0.50, 0.60),
        "limbs": [("neck", (0.38, 0.26), (0.46, 0.12)), ("neck", (0.63, 0.25), (0.55, 0.11)),
                  ("hip", (0.41, 0.75), (0.40, 0.93)), ("hip", (0.59, 0.73), (0.63, 0.89))],
        "props": [("bigball", (0.505, 0.06), 0.065)]},
    "dunker": {
        "head": (0.48, 0.27), "neck": (0.50, 0.37), "hip": (0.56, 0.60),
        "limbs": [("neck", (0.40, 0.22), (0.34, 0.08)), ("neck", (0.62, 0.40), (0.72, 0.46)),
                  ("hip", (0.44, 0.74), (0.50, 0.92)), ("hip", (0.68, 0.72), (0.70, 0.90))],
        "props": [("bigball", (0.32, 0.05), 0.065)]},
    "quarterback": {
        "head": (0.50, 0.19), "neck": (0.50, 0.30), "hip": (0.53, 0.56),
        "limbs": [("neck", (0.66, 0.28), (0.71, 0.13)), ("neck", (0.36, 0.34), (0.25, 0.29)),
                  ("hip", (0.40, 0.72), (0.31, 0.92)), ("hip", (0.63, 0.72), (0.71, 0.92))],
        "props": [("football", (0.74, 0.10), 0.05)]},
    "runner": {
        "head": (0.38, 0.21), "neck": (0.43, 0.30), "hip": (0.57, 0.53),
        "limbs": [("neck", (0.28, 0.31), (0.13, 0.30)), ("neck", (0.58, 0.41), (0.47, 0.37)),
                  ("hip", (0.40, 0.63), (0.43, 0.83)), ("hip", (0.71, 0.66), (0.86, 0.71))],
        "props": [("football", (0.50, 0.36), 0.05)]},
    "skater": {
        "head": (0.38, 0.23), "neck": (0.43, 0.32), "hip": (0.58, 0.52),
        "limbs": [("neck", (0.40, 0.44), (0.44, 0.52)), ("neck", (0.30, 0.42), (0.30, 0.60)),
                  ("hip", (0.47, 0.68), (0.40, 0.87)), ("hip", (0.73, 0.65), (0.89, 0.78))],
        "props": [("stick", (0.47, 0.46), (0.16, 0.88)), ("blade", (0.40, 0.89), (0.30, 0.89)),
                  ("blade", (0.92, 0.79), (0.82, 0.76))]},
    "kicker": {
        "head": (0.48, 0.20), "neck": (0.48, 0.30), "hip": (0.50, 0.55),
        "limbs": [("neck", (0.32, 0.36), (0.20, 0.44)), ("neck", (0.66, 0.34), (0.80, 0.28)),
                  ("hip", (0.49, 0.73), (0.47, 0.92)), ("hip", (0.64, 0.70), (0.78, 0.60))],
        "props": [("bigball", (0.27, 0.86), 0.06)]},
    "driver": {     # racing: an open-wheel car side on, the driver's helmet in the cockpit
        "head": (0.50, 0.615), "neck": (0.50, 0.66), "hip": (0.50, 0.68),
        "limbs": [],
        "props": [("car",)]},
    "golfer": {     # at address: bent over the ball, the club grounded
        "head": (0.40, 0.25), "neck": (0.45, 0.34), "hip": (0.60, 0.52),
        "limbs": [("neck", (0.45, 0.50), (0.43, 0.63)), ("neck", (0.49, 0.50), (0.45, 0.63)),
                  ("hip", (0.57, 0.72), (0.54, 0.92)), ("hip", (0.67, 0.72), (0.71, 0.92))],
        "props": [("club", (0.44, 0.63), (0.30, 0.91)), ("blade", (0.33, 0.92), (0.24, 0.92)),
                  ("ball", (0.17, 0.915), 0.025)]},
    "boxer": {
        "head": (0.50, 0.21), "neck": (0.50, 0.32), "hip": (0.52, 0.57),
        "limbs": [("neck", (0.36, 0.36), (0.26, 0.28)), ("neck", (0.64, 0.40), (0.56, 0.30)),
                  ("hip", (0.40, 0.73), (0.33, 0.92)), ("hip", (0.62, 0.73), (0.69, 0.92))],
        "props": [("glove", (0.25, 0.27), 0.05), ("glove", (0.55, 0.29), 0.05)]},
}
SPORT_POSES = {"baseball": ["batter", "batter", "pitcher"], "basketball": ["shooter", "dunker"],
               "football": ["quarterback", "runner"], "hockey": ["skater"], "soccer": ["kicker"],
               "racing": ["driver"], "golf": ["golfer"], "boxing": ["boxer"], "other": ["golfer"]}


FACING = {"batter": -1, "pitcher": -1, "shooter": -1, "dunker": -1, "quarterback": -1, "runner": -1, "skater": -1,
          "kicker": -1, "driver": -1, "golfer": -1, "boxer": -1}
GEAR = {"batter": "cap", "pitcher": "cap", "golfer": "cap", "quarterback": "helmet", "runner": "helmet", "skater": "lid",
        "driver": "visor"}


def pictogram(size, pose, colour, mirror=False, accent=(250, 250, 250), ground=None):
    """The figure, drawn at three times size and brought down smooth, on a clear RGBA layer."""
    k = 3
    w, h = size[0] * k, size[1] * k
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    s = min(w, h * 0.72)                      # strokes scale with the figure, not the box's height
    ox = (w - s) / 2

    def P(p):
        x = 1 - p[0] if mirror else p[0]
        return (ox + x * s, p[1] * h)

    def stroke(a, b, width, col=colour):
        a, b = P(a), P(b)
        d.line([a, b], fill=col, width=int(width))
        r = width / 2
        for q in (a, b):
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=col)

    limb, torso = s * 0.105, s * 0.175
    po = POSES[pose]
    for kind, *args in po["props"]:          # long props behind the figure
        if kind in ("bat", "stick", "club"):
            stroke(args[0], args[1], s * (0.035 if kind == "bat" else 0.025))
        elif kind == "blade":
            stroke(args[0], args[1], s * 0.02)
        elif kind == "car":
            d.polygon([P(q) for q in [(0.04, 0.80), (0.28, 0.75), (0.40, 0.69), (0.58, 0.64), (0.70, 0.66),
                                      (0.88, 0.70), (0.88, 0.81), (0.04, 0.83)]], fill=colour)
            d.polygon([P(q) for q in [(0.02, 0.81), (0.16, 0.81), (0.16, 0.85), (0.02, 0.85)]], fill=colour)
            d.polygon([P(q) for q in [(0.82, 0.57), (0.96, 0.57), (0.96, 0.62), (0.82, 0.62)]], fill=colour)
            stroke((0.89, 0.62), (0.87, 0.72), s * 0.025)
            for (wx, wy), wr in [((0.22, 0.81), 0.085), ((0.76, 0.80), 0.10)]:
                cx, cy = P((wx, wy))
                rr = wr * s
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=colour)
                d.ellipse([cx - rr * 0.35, cy - rr * 0.35, cx + rr * 0.35, cy + rr * 0.35], fill=accent)
    if po["limbs"]:
        stroke(po["neck"], po["hip"], torso)
    for root, mid, end in po["limbs"]:
        stroke(po[root], mid, limb)
        stroke(mid, end, limb)
    hx, hy = P(po["head"])
    r = s * (0.085 if po["limbs"] else 0.06)
    face = FACING[pose] * (-1 if mirror else 1)            # which way the figure looks, in image x
    gear = GEAR.get(pose)
    if gear == "helmet":
        r *= 1.15
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=colour)
    if gear == "cap":       # the peak of a ball cap
        d.rounded_rectangle([min(hx, hx + face * r * 1.75), hy - r * 0.62, max(hx, hx + face * r * 1.75), hy - r * 0.30],
                            radius=int(r * 0.15), fill=colour)
    elif gear == "helmet":  # a face mask in the ground colour, then its cage
        bg = ground or (255, 255, 255, 0)
        x0 = hx + face * r * 0.35
        d.line([(x0, hy - r * 0.05), (hx + face * r * 1.15, hy - r * 0.05)], fill=colour, width=int(r * 0.28))
        d.line([(x0, hy + r * 0.45), (hx + face * r * 1.15, hy + r * 0.45)], fill=colour, width=int(r * 0.28))
        d.line([(hx + face * r * 1.08, hy - r * 0.15), (hx + face * r * 1.08, hy + r * 0.6)], fill=colour, width=int(r * 0.26))
        d.ellipse([hx + face * r * 0.55 - r * 0.22, hy - r * 0.55, hx + face * r * 0.55 + r * 0.22, hy - r * 0.15], fill=bg)
    elif gear == "lid":     # a hockey helmet's visor
        d.line([(hx, hy - r * 0.1), (hx + face * r * 1.3, hy - r * 0.1)], fill=colour, width=int(r * 0.32))
    elif gear == "visor":
        d.rectangle([min(hx, hx + face * r * 0.95), hy - r * 0.35, max(hx, hx + face * r * 0.95), hy + r * 0.05],
                    fill=accent)
    for kind, *args in po["props"]:          # balls in front
        if kind in ("ball", "bigball", "glove"):
            (cx, cy), r = P(args[0]), args[1] * s
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=accent if kind == "ball" else colour,
                      outline=colour, width=int(s * 0.012))
        elif kind == "football":
            (cx, cy), r = P(args[0]), args[1] * s
            d.ellipse([cx - r * 1.5, cy - r, cx + r * 1.5, cy + r], fill=colour)
    return lay.resize(size, Image.LANCZOS)


def surface(d, box, sport, rng):
    """The ground the figure stands on, by sport: grass and a dirt line, a gridiron, a hardwood floor, ice with
    its lines, a striped pitch, a fairway, asphalt, a ring's canvas."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if sport == "basketball":
        d.rectangle(box, fill=(196, 146, 92))
        for i in range(0, h, 9):
            d.line([(x0, y0 + i), (x1, y0 + i)], fill=(176, 126, 76), width=2)
        d.line([(x0, y0 + h * 0.35), (x1, y0 + h * 0.35)], fill=(250, 246, 236), width=4)
    elif sport == "hockey":
        d.rectangle(box, fill=(226, 234, 240))
        d.rectangle([x0, y0, x1, y0 + 6], fill=(240, 240, 236))         # the boards' kick plate
        d.line([(x0 + w * 0.7, y0 + 6), (x0 + w * 0.62, y1)], fill=(60, 90, 170), width=7)
        d.line([(x0 + w * 0.18, y0 + 6), (x0 + w * 0.08, y1)], fill=(190, 40, 40), width=5)
    elif sport == "football":
        d.rectangle(box, fill=(64, 118, 66))
        for k in range(-2, 7):
            xa = x0 + w * (0.1 + 0.22 * k)
            d.line([(xa, y0), (xa - h * 0.6, y1)], fill=(236, 240, 232), width=3)
    elif sport == "soccer":
        d.rectangle(box, fill=(70, 128, 70))
        for k in range(0, h, 28):
            d.rectangle([x0, y0 + k, x1, y0 + k + 14], fill=(80, 140, 78))
    elif sport == "racing":
        d.rectangle(box, fill=(84, 86, 92))
        for k in range(0, w, 40):
            d.rectangle([x0 + k, y0 + h * 0.55, x0 + k + 22, y0 + h * 0.55 + 6], fill=(236, 236, 230))
    elif sport == "boxing":
        d.rectangle(box, fill=(214, 206, 188))
        for k, col in enumerate([(190, 40, 40), (240, 240, 240), (40, 60, 150)]):
            d.line([(x0, y0 - 18 - k * 16), (x1, y0 - 18 - k * 16)], fill=col, width=4)
    elif sport == "golf":
        d.rectangle(box, fill=(96, 150, 80))
        d.ellipse([x0 + w * 0.55, y0 + h * 0.15, x0 + w * 1.3, y0 + h * 0.9], fill=(116, 170, 94))
    else:                                   # baseball and the rest: grass, the base path's dirt
        d.rectangle(box, fill=(66, 118, 66))
        d.polygon([(x0, y0 + h * 0.45), (x1, y0 + h * 0.2), (x1, y0 + h * 0.42), (x0, y0 + h * 0.75)], fill=(168, 122, 84))


def pose_for(c, rng):
    sport = c["sport"] if c["sport"] != "other" else DETAIL.get(c["id"], "other")
    return rng.choice(SPORT_POSES.get(sport, SPORT_POSES["other"]))


def scribble(d, box, rng, colour, width=5):
    """An autograph: a capital, a run of cursive loops of uneven height leaning right, and a flourish under it.
    No real person's signature: just the shape of one."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    mid = y0 + h * 0.62
    slant = 0.35
    pts = []

    def put(x, y):
        pts.append((x + (mid - y) * slant, y))

    # the capital: a tall loop
    cx = x0 + (x1 - x0) * 0.05
    for i in range(40):
        a = i / 39 * 2 * math.pi
        put(cx + math.sin(a) * h * 0.22, mid - (1 - math.cos(a)) / 2 * h * 1.15)
    x = cx + h * 0.15
    words = 2 if rng.random() < 0.6 else 1
    for w in range(words):
        if w:                                    # lift the pen, a gap, another capital
            d.line(pts, fill=colour, width=width, joint="curve")
            pts = []
            x += h * 0.55
            for i in range(30):
                a = i / 29 * 2 * math.pi
                put(x + math.sin(a) * h * 0.18, mid - (1 - math.cos(a)) / 2 * h * 1.0)
            x += h * 0.12
        n = rng.randint(4, 7) if w == words - 1 else rng.randint(2, 4)
        step = (x1 - x0) * (0.62 if words == 1 else 0.33) / n
        for k in range(n):
            tall = rng.random() < 0.28
            hk = h * (rng.uniform(0.75, 1.05) if tall else rng.uniform(0.28, 0.42))
            for i in range(18):
                a = i / 17 * 2 * math.pi
                put(x + step * i / 17 + math.sin(a) * step * 0.35, mid - (1 - math.cos(a)) / 2 * hk)
            x += step
    # the tail runs off and comes back under the name
    put(x + h * 0.4, mid - h * 0.15)
    d.line(pts, fill=colour, width=width, joint="curve")
    fl = [(x0 + (x1 - x0) * 0.08 + t * (x1 - x0) * 0.85, mid + h * 0.30 - math.sin(t * math.pi) * h * 0.18)
          for t in [i / 30 for i in range(31)]]
    d.line(fl, fill=colour, width=max(2, width - 2), joint="curve")


def patch(im, box, rng, logo=False):
    """A swatch of jersey in its window: stripes of two or three colours; a logoman's is the bigger, with a
    plain white silhouette on it (no league's mark)."""
    x0, y0, x1, y1 = [int(v) for v in box]
    cols = rng.sample([(160, 20, 30), (20, 40, 110), (240, 240, 235), (200, 150, 30), (30, 110, 60), (90, 30, 120)], 3)
    sw = Image.new("RGB", (x1 - x0, y1 - y0), cols[0])
    sd = ImageDraw.Draw(sw)
    for i in range(0, sw.width + sw.height, 26):
        sd.line([(i, 0), (i - sw.height, sw.height)], fill=cols[1], width=11)
    if logo:
        lw, lh = sw.width * 0.30, sw.height * 0.70
        cx, cy = sw.width / 2, sw.height / 2
        sd.rounded_rectangle([cx - lw / 2, cy - lh / 2, cx + lw / 2, cy + lh / 2], radius=int(lw * 0.3), fill=(244, 242, 236))
        fig = pictogram((int(lw * 0.9), int(lh * 0.9)), "dunker", (24, 28, 60))
        sw.paste(fig, (int(cx - fig.width / 2), int(cy - fig.height / 2)), fig)
    for _ in range(1800):                     # the weave
        px, py = rng.randrange(sw.width), rng.randrange(sw.height)
        v = sw.getpixel((px, py))
        sw.putpixel((px, py), tuple(max(0, c - 28) for c in v))
    im.paste(sw, (x0, y0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x0 - 5, y0 - 5, x1 + 5, y1 + 5], radius=12, outline=(212, 175, 70), width=6)


def sheen(im, box, strength=0.45):
    """A refractor's rainbow, laid over box."""
    x0, y0, x1, y1 = [int(v) for v in box]
    w, h = x1 - x0, y1 - y0
    yy, xx = np.mgrid[0:h, 0:w]
    t = (xx / w * 0.8 + yy / h * 1.3) * 2 * math.pi
    rgb = np.stack([np.sin(t) * 0.5 + 0.5, np.sin(t + 2.1) * 0.5 + 0.5, np.sin(t + 4.2) * 0.5 + 0.5], -1) * 255
    region = np.asarray(im.crop((x0, y0, x1, y1)), float)
    out = region * (1 - strength) + rgb * strength
    im.paste(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), (x0, y0))


def illustrated(c):
    """The card drawn, not photographed: a layout of its era, its player as a pictogram of their sport, and
    the marks of what kind of card it is (a parallel's foil frame, an autograph, a patch, a refractor's sheen,
    a serial number).  Every card gets one where there is no scan, so the film needs no photographs."""
    rng = random.Random(c["id"])
    year = c["year"]
    sport = SPORT_COLOURS.get(c["sport"], SPORT_COLOURS["other"])
    last = c["label"][0]
    head = f"{c['season']} {c['set']}" + (f"  #{c['number']}" if c["number"] else "")
    var = "" if c["variant"] == "Base" else c["variant"]
    vl = var.lower()
    auto = "auto" in vl
    is_patch = any(k in vl for k in ("patch", "logoman", "jersey", "relic", "rpa"))
    shiny = any(k in vl for k in ("refractor", "prizm", "chrome", "superfractor", "gold", "silver", "black")) or \
        any(k in c["set"].lower() for k in ("chrome", "prizm", "finest"))
    serial = re.search(r"(\d+/\d+|/\d+)", var)
    pose = pose_for(c, rng)
    mirror = rng.random() < 0.4
    sport_name = c["sport"] if c["sport"] != "other" else DETAIL.get(c["id"], "other")
    if year < 1948:                     # tobacco, caramel and gum cards: cream, a painted ground, a caption
        border, ink = (236, 226, 200), (60, 40, 24)
        ground = rng.choice([(176, 196, 208), (190, 206, 170), (214, 178, 160), (214, 196, 140)])
        im = Image.new("RGB", (W, H), border)
        d = ImageDraw.Draw(im)
        box = (24, 24, W - 24, H - 92)
        d.rectangle(box, fill=ground)
        fig_col, fig_box = (78, 58, 44), (40, 40, W - 40, H - 96)
        style = "tobacco"
    elif year < 1980:                   # white border, sky over a green field, a banner with the name
        im = Image.new("RGB", (W, H), (246, 244, 236))
        d = ImageDraw.Draw(im)
        box = (24, 24, W - 24, H - 24)
        sky = rng.choice([(150, 190, 220), (170, 200, 225), (200, 190, 160)])
        d.rectangle(box, fill=sky)
        surface(d, (24, int(H * 0.66), W - 24, H - 24), sport_name, rng)
        fig_col, fig_box = (34, 34, 52), (34, 44, W - 34, H - 110)
        style = "vintage"
    elif year < 2000:                   # a stadium behind; the set decides the frame (same set, same frame)
        style = ["frame", "white", "side"][sum(map(ord, c["set"])) % 3]
        if style == "frame":            # a coloured border, a nameplate across the bottom
            im = Image.new("RGB", (W, H), sport)
            d = ImageDraw.Draw(im)
            d.rectangle([20, 20, W - 20, H - 20], fill=(250, 250, 250))
            box = (30, 30, W - 30, H - 104)
        elif style == "white":          # a white card, a ruled photo, a slanted ribbon with the name
            im = Image.new("RGB", (W, H), (248, 248, 244))
            d = ImageDraw.Draw(im)
            box = (26, 26, W - 26, H - 74)
            d.rectangle([box[0] - 6, box[1] - 6, box[2] + 6, box[3] + 6], fill=sport)
        else:                           # a white card, the name up a coloured bar on the left
            im = Image.new("RGB", (W, H), (246, 246, 242))
            d = ImageDraw.Draw(im)
            box = (84, 24, W - 22, H - 54)
            d.rectangle([22, 24, 76, H - 54], fill=sport)
        for i in range(box[1], box[3]):          # dusk over the stands
            t = (i - box[1]) / (box[3] - box[1])
            d.line([(box[0], i), (box[2], i)], fill=tuple(int(a + (b - a) * t) for a, b in zip((120, 150, 190), (230, 200, 160))))
        band = int(box[1] + (box[3] - box[1]) * 0.62)
        surface(d, (box[0], band, box[2], box[3]), sport_name, rng)
        for _ in range(240):                     # the crowd
            x, y = rng.randrange(box[0], box[2]), rng.randrange(band - 40, band)
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=rng.choice([(90, 80, 90), (150, 60, 50), (200, 190, 170), (60, 70, 110)]))
        fig_col, fig_box = (28, 30, 44), (box[0] + 6, box[1] + 20, box[2] - 6, box[3] - 4)
    else:                               # modern: a dark frame, the photo a hard-lit colour field
        im = Image.new("RGB", (W, H), (22, 22, 28))
        d = ImageDraw.Draw(im)
        box = (18, 18, W - 18, H - 90)
        base = tuple(int(v * 0.55) for v in sport)
        for i in range(box[1], box[3]):
            t = (i - box[1]) / (box[3] - box[1])
            d.line([(box[0], i), (box[2], i)], fill=tuple(int(v * (1.25 - 0.6 * t)) for v in base))
        fig_col, fig_box = (245, 245, 248), (30, 40, W - 30, H - 96)
        style = "modern"
    if shiny and year >= 1990:
        sheen(im, box, 0.38 if "superfractor" not in vl and "gold" not in vl else 0.25)
        if "superfractor" in vl or "gold" in vl:
            gold = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (212, 170, 60))
            im.paste(Image.blend(im.crop(box), gold, 0.45), box[:2])
        d = ImageDraw.Draw(im)
    if is_patch:     # the figure smaller, above the swatch
        fig_box = (fig_box[0] + 40, fig_box[1], fig_box[2] - 40, int(fig_box[1] + (fig_box[3] - fig_box[1]) * 0.55))
    accent = (250, 250, 250) if fig_col[0] < 128 else (40, 40, 40)
    players = min(3, last.count(" / ") + 1)
    poses = SPORT_POSES.get(sport_name, SPORT_POSES["other"])
    if players == 1:
        fig = pictogram((fig_box[2] - fig_box[0], fig_box[3] - fig_box[1]), pose, fig_col, mirror, accent)
        im.paste(fig, fig_box[:2], fig)
    else:            # side by side, a little overlapped, the outer ones facing in
        fw = fig_box[2] - fig_box[0]
        each = int(fw / (players * 0.78 + 0.22))
        fh = int((fig_box[3] - fig_box[1]) * (0.86 if players > 2 else 0.94))
        for k in range(players):
            x = fig_box[0] + int(k * each * 0.78)
            pk = poses[(poses.index(pose) + k) % len(poses)]
            fig = pictogram((each, fh), pk, fig_col, mirror=(k < players / 2), accent=accent)
            im.paste(fig, (x, fig_box[3] - fh), fig)
    d = ImageDraw.Draw(im)
    if is_patch:
        logo = "logoman" in vl
        pw = (W - 120) if logo else (W - 170)
        px0 = (W - pw) // 2
        py0 = int(fig_box[3] + 10)
        patch(im, (px0, py0, px0 + pw, py0 + (120 if logo else 90)), rng, logo)
        d = ImageDraw.Draw(im)
    if auto:
        ay = H - 190 if not is_patch else H - 132
        scribble(d, (70, ay - 26, W - 70, ay + 26), rng, (20, 40, 150), 5)
    # the name
    if style == "tobacco":
        f = fit(d, last, "Graduate-Regular.ttf", 40, W - 60)
        d.text((W / 2, H - 64), last, font=f, fill=ink, anchor="mm")
    elif style == "vintage":
        d.rectangle([24, H - 112, W - 24, H - 56], fill=sport)
        f = fit(d, last, "AlfaSlabOne-Regular.ttf", 42, W - 80)
        d.text((W / 2, H - 84), last, font=f, fill=(255, 250, 235), anchor="mm")
    elif style == "frame":
        d.rectangle([20, H - 100, W - 20, H - 20], fill=sport)
        f = fit(d, last, "Anton-Regular.ttf", 54, W - 70)
        d.text((W / 2, H - 60), last, font=f, fill="white", anchor="mm")
    elif style == "white":
        d.polygon([(10, H - 112), (W * 0.80, H - 128), (W * 0.84, H - 68), (14, H - 52)], fill=sport)
        f = fit(d, last, "Anton-Regular.ttf", 46, W * 0.70)
        d.text((W * 0.43, H - 90), last, font=f, fill="white", anchor="mm")
    elif style == "side":
        f = fit(d, last, "Anton-Regular.ttf", 44, H - 140)
        tw = int(d.textlength(last, font=f)) + 20
        lay = Image.new("RGBA", (tw, 60), (0, 0, 0, 0))
        ImageDraw.Draw(lay).text((tw / 2, 30), last, font=f, fill="white", anchor="mm")
        lay = lay.rotate(90, expand=True)
        im.paste(lay, (49 - lay.width // 2, H - 64 - lay.height), lay)
        d = ImageDraw.Draw(im)
    else:
        f = fit(d, last, "Anton-Regular.ttf", 46, W - 70)
        d.text((W / 2, H - 56), last, font=f, fill=(235, 235, 240), anchor="mm")
    if var:   # a parallel or an insert: a foil frame and its name
        d.rectangle([6, 6, W - 6, H - 6], outline=(214, 172, 60), width=8)
        fv = fit(d, var.upper(), "Inter-SemiBold.otf", 20, W - 60)
        d.text((W / 2, 46), var.upper(), font=fv, fill=(214, 172, 60), anchor="mm",
               stroke_width=2, stroke_fill=(20, 20, 20))
    if serial:
        fs = font("Anton-Regular.ttf", 30)
        d.text((W - 36, H - 128 if year >= 2000 else H - 140), serial.group(1),
               font=fs, fill=(214, 172, 60), anchor="rm", stroke_width=2, stroke_fill=(20, 20, 20))
    fh = fit(d, head.upper(), "Inter-SemiBold.otf", 18, W - 50)
    if style in ("frame", "modern"):
        d.text((W / 2, H - 14), head.upper(), font=fh, fill="white", anchor="md", stroke_width=1, stroke_fill=(0, 0, 0))
    elif style in ("white", "side"):
        d.text((W / 2 + (30 if style == "side" else 0), H - 16), head.upper(), font=fh, fill=(40, 40, 46), anchor="md")
    else:
        d.text((W / 2, 12), head.upper(), font=fh, fill=(30, 30, 30), anchor="ma")
    if DRAFT:      # the working copy's reminder that this is not the real card
        tag = Image.new("RGBA", (300, 40), (0, 0, 0, 0))
        td = ImageDraw.Draw(tag)
        td.rectangle([0, 0, 299, 39], fill=(255, 255, 255, 200), outline=(200, 0, 0, 255), width=3)
        td.text((150, 20), "NO SCAN YET", font=font("Inter-SemiBold.otf", 24), fill=(200, 0, 0, 255), anchor="mm")
        tag = tag.rotate(90, expand=True)
        im.paste(tag, (W - 52, 120), tag)
    return im


def real_scan(c):
    """The card's own scan, cropped to the card beforehand.  A scan near the modern card's shape (2.5 x 3.5 in)
    fills the face; an older card of another shape (a T206 is 1 7/16 x 2 5/8 in, a Goudey 2 3/8 x 2 7/8) is
    never cropped, which would cut its caption off: it stands whole, at its true size against the modern card's,
    on the dark backing of the holder it sits in."""
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = ROOT / "faces_in" / f"{c['id']}.{ext}"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        w, h = im.size
        if abs((w / h) / (W / H) - 1) < 0.06:
            return im.resize((W, H), Image.LANCZOS)
        size = SCAN_SIZE_IN.get(c["id"])
        if size:                                  # true size, against the 2.5 x 3.5 in face
            fw, fh = W * size[0] / 2.5, H * size[1] / 3.5
            k = min(fw / w, fh / h)
        else:                                     # size unknown: as large as the face allows
            k = min(W * 0.94 / w, H * 0.94 / h)
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
        face = Image.new("RGB", (W, H), (34, 32, 30))
        face.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
        return face
    return None


def scan_sizes():
    """faces_in/sources.csv: where each scan came from, its licence and the card's size in inches."""
    out = {}
    p = ROOT / "faces_in" / "sources.csv"
    if p.exists():
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            if r.get("width_in") and r.get("height_in"):
                out[r["id"]] = (float(r["width_in"]), float(r["height_in"]))
    return out


SCAN_SIZE_IN = scan_sizes()


def slab_label(c):
    """The graded slab's label: a plain cream label (no grader's trade dress) naming the card and its grade."""
    im = Image.new("RGB", (480, 132), (238, 233, 220))
    d = ImageDraw.Draw(im)
    d.rectangle([3, 3, 476, 128], outline=(120, 30, 24), width=4)
    head = f"{c['season']} {c['set']}" + (f" #{c['number']}" if c["number"] else "")
    f1 = fit(d, head.upper(), "Inter-SemiBold.otf", 26, 300)
    d.text((16, 34), head.upper(), font=f1, fill=(30, 26, 22), anchor="lm")
    f2 = fit(d, c["player"].upper(), "Inter-SemiBold.otf", 26, 300)
    d.text((16, 70), c["player"].upper(), font=f2, fill=(30, 26, 22), anchor="lm")
    var = "" if c["variant"] == "Base" else c["variant"].upper()
    if var:
        f3 = fit(d, var, "Inter-SemiBold.otf", 20, 300)
        d.text((16, 104), var, font=f3, fill=(90, 70, 40), anchor="lm")
    grade = (c.get("grade") or "").upper()
    grade = grade if grade and grade not in ("RAW", "NOT STATED") else "GRADED"
    f4 = fit(d, grade, "Anton-Regular.ttf", 54, 140)
    d.text((400, 66), grade, font=f4, fill=(120, 30, 24), anchor="mm")
    return im


def money_text(v):
    return f"${v:,.2f}" if v < 100 else f"${v:,.0f}"


def tent(c):
    """A fluorescent orange card-show price sticker with the price in black marker."""
    rng = random.Random(c["id"] + "tent")
    im = Image.new("RGB", (320, 160), (255, 106, 28))
    d = ImageDraw.Draw(im)
    for _ in range(400):   # the sticker's grain
        x, y = rng.randrange(320), rng.randrange(160)
        d.point((x, y), fill=(255, 90 + rng.randrange(40), 20 + rng.randrange(30)))
    text = money_text(c["value"])
    f = fit(d, text, "Anton-Regular.ttf", 92, 280)
    d.text((160 + rng.uniform(-4, 4), 84 + rng.uniform(-3, 3)), text, font=f, fill=(18, 14, 12), anchor="mm")
    return im.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=(255, 106, 28)).filter(ImageFilter.GaussianBlur(0.6))


def bill_top():
    """Plain and stylized on purpose: green on pale paper, a blank oval, "100" in the corners."""
    w, h = 1024, 435
    im = Image.new("RGB", (w, h), (214, 222, 204))
    d = ImageDraw.Draw(im)
    rng = random.Random(7)
    for _ in range(9000):
        x, y = rng.randrange(w), rng.randrange(h)
        g = rng.randrange(-14, 14)
        d.point((x, y), fill=(196 + g, 210 + g, 190 + g))
    ink = (52, 92, 70)
    d.rectangle([18, 18, w - 18, h - 18], outline=ink, width=10)
    d.rectangle([40, 40, w - 40, h - 40], outline=ink, width=3)
    d.ellipse([w / 2 - 120, h / 2 - 150, w / 2 + 120, h / 2 + 150], outline=ink, width=8, fill=(204, 214, 194))
    f = font("AlfaSlabOne-Regular.ttf", 74)
    for (x, y) in ((110, 92), (w - 110, 92), (110, h - 92), (w - 110, h - 92)):
        d.text((x, y), "100", font=f, fill=ink, anchor="mm")
    f2 = font("Graduate-Regular.ttf", 34)
    d.text((w / 2, 66), "ONE HUNDRED", font=f2, fill=ink, anchor="mm")
    return im.filter(ImageFilter.GaussianBlur(0.8))


def main():
    global DRAFT
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="mark every card without a scan NO SCAN YET")
    DRAFT = ap.parse_args().draft
    story = json.loads((OUT / "story.json").read_text())
    for sub in ("faces", "tents", "assets", "labels"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    beat_ids = [cid for b in story["beats"] for cid in b["cards"]]
    real = 0
    wanted = []
    for c in story["cards"]:
        im = real_scan(c)
        if im is None:
            im = illustrated(c)
            prio = (0 if c["id"] == story["winner"] else 1 if c["id"] in beat_ids else 2, -c["value"])
            wanted.append((prio, c))
        else:
            real += 1
        im.save(OUT / "faces" / f"{c['id']}.png")
        tent(c).save(OUT / "tents" / f"{c['id']}.png")
        if c["value"] >= 1000:
            slab_label(c).save(OUT / "labels" / f"{c['id']}.png")
    bill_top().save(OUT / "assets" / "bill_top.png")
    wanted.sort(key=lambda t: t[0])
    with open(OUT / "faces_wanted.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "why", "season", "set", "number", "player", "variant", "value_usd"])
        for (p, _), c in wanted:
            w.writerow([c["id"], ["the winner", "a beat", "the field"][p], c["season"], c["set"], c["number"],
                        c["player"], c["variant"], c["value"]])
    print(f"{len(story['cards'])} faces: {real} real scans, {len(wanted)} illustrated (out/faces_wanted.csv lists them)")


if __name__ == "__main__":
    main()
