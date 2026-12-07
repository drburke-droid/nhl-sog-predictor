"""
Paint the tin runners and their name tags.

The figures are lithographed tin plates in the spirit of the hockey race's (one
die, many paint jobs), drawn for a vibrating football board: a back in full
stride, three-quarters on, leaning into it, the near leg driving off the
ground behind him and the far knee coming through.  The plate stands in a
plastic base (built in Blender) by a tab along its bottom edge.

The front is his chest side: the face in the shade of the helmet and its mask,
the number on his chest.  The back is the mirror image of the plate, his back:
the number (and, from 1970, or 1960 in the AFL, the name above it).  Sleeves to
the wrist and gloves; the kit follows the era: a leather helmet and canvas
pants before 1950, no face mask until 1955, a single bar to 1962, a cage after.

    python greatest_race_football/figures.py      ->  out/assets/
        silhouette.json        the plate's outline (metres, origin at the base's centre on the board)
        fig_<id>_<look>.png    front | back, 2 x W x H
        fig_relief.png         the emboss, front | back (shared)
        fig_wear.png           where the paint is worn to bare tin, front | back (shared)
        card_<id>_<look>.png   name tag, CARD_PX
    python greatest_race_football/figures.py --sample   ->  out/assets/sample_figures.png
"""
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from team_colors import hex_rgb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
ASSETS = OUT / "assets"
FONTS = ROOT / "fonts"

# The drawing is laid out in print pixels (the plate as seen from the front), supersampled SS times.
W, H = 720, 840
SS = 2
GROUND = 760                     # the soles: the base's top
TAB_BOT = 823                    # the tab's bottom edge, down in the base's slot
PIVOT_X = 352                    # the base's centre
PX_PER_M = 10500.0
BASE_H = (TAB_BOT - GROUND) / PX_PER_M     # the base's height (blender/build_scene.py BASE_H)
LIFT = 0.0003                    # the tab clears the bottom of the slot by this much

INK = (34, 26, 22)
WHITE = (241, 238, 229)          # the plate's enamel
RUST, TIN = (128, 74, 38), (168, 166, 158)
SHADE_FACE = (92, 70, 60)        # his face, in the shade of his helmet
SHOE = (30, 28, 27)
LIGHT = np.array([-0.42, -0.52, 0.74])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
MASK_FROM, CAGE_FROM, COLOUR_MASK_FROM = 1955, 1963, 1985
NAMES_FROM = {"nfl": 1970, "afl": 1960}
CARD_PX = (1040, 256)            # 0.13 x 0.032 m (build_scene: CARD_W, CARD_H)

# ---------------------------------------------------------------- the pose
# print pixels, front view: he runs to the right, his right (near) side toward you, leaning into it

def lean(pts, top=180, bottom=440, by=40):
    """Shift the upper body forward: by pixels at the shoulders, nothing at the hips."""
    return [(x + by * float(np.clip((bottom - y) / (bottom - top), 0, 1)), y) for x, y in pts]


HELMET = lean([(372, 118), (380, 84), (404, 62), (436, 56), (466, 64), (488, 86), (497, 116), (494, 146),
               (482, 168), (458, 180), (430, 182), (402, 176), (384, 160)])
FACE = lean([(452, 112), (478, 106), (494, 118), (496, 146), (486, 170), (464, 178), (448, 166), (444, 138)])
EAR_HOLE = (*lean([(434, 134)])[0], 9)
STRIPE = lean([(500, 92), (484, 68), (456, 57), (426, 60), (402, 72), (386, 92)])
PADS = lean([(352, 222), (366, 198), (400, 184), (446, 184), (486, 196), (512, 218), (514, 244), (494, 258),
             (450, 256), (396, 262), (360, 256)])
TORSO = lean([(362, 236), (398, 224), (452, 226), (500, 238), (506, 280), (488, 340), (470, 398), (458, 438),
              (402, 444), (366, 432), (356, 384), (352, 320), (354, 270)])
PANTS = [(360, 420), (412, 426), (462, 424), (490, 448), (500, 486), (478, 520), (430, 528), (392, 540),
         (352, 548), (336, 500), (346, 460)]
BELT = [(360, 422), (462, 424), (468, 440), (356, 440)]
# limbs: (joint, joint, radius) chains
LEG_NEAR = [(380, 498, 42), (306, 604, 31), (222, 690, 22)]       # thigh, shin: driving off behind
FOOT_NEAR = [(238, 674), (214, 700), (182, 730), (158, 752), (168, 763), (200, 760), (238, 726), (254, 694)]
LEG_FAR = [(452, 484, 40), (560, 540, 31), (548, 668, 22)]         # the knee driving through
FOOT_FAR = [(530, 660), (562, 654), (580, 676), (622, 694), (626, 714), (572, 716), (528, 698)]
ARM_NEAR = [(494, 240, 30), (540, 322, 25), (604, 270, 21)]       # pumping forward
FIST_NEAR = (612, 262, 23)
ARM_FAR = [(418, 238, 27), (350, 302, 22), (330, 376, 19)]        # swung back, behind him
FIST_FAR = (328, 390, 21)
SLEEVE_BANDS = (0.58, 0.72)      # stripes round the near upper arm, as far along it
CHEST_NUM = lean([(444, 320)])[0]
BACK_NUM = lean([(442, 326)])[0]
NAME_AT = lean([(456, 266)])[0]   # clear of the arm swung back over his shoulder
TAB = (140, GROUND - 4, 600, TAB_BOT)       # the tab along the bottom, into the base
FACE_AT = lean([(470, 140)])[0]


def catmull(pts, closed=True, n=10):
    p = np.asarray(pts, float)
    p = np.vstack([p[-1], p, p[0], p[1]]) if closed else np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(p[-2])
    return [tuple(q) for q in out]


def capsule(p0, p1, r0, r1, n=14):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    u = d / (np.hypot(*d) + 1e-9)
    ang = np.arctan2(u[0], -u[1])
    pts = [tuple(p1 + r1 * np.array([np.cos(a), np.sin(a)])) for a in np.linspace(ang, ang - np.pi, n)]
    pts += [tuple(p0 + r0 * np.array([np.cos(a), np.sin(a)])) for a in np.linspace(ang - np.pi, ang - 2 * np.pi, n)]
    return pts


def limb(chain):
    """A limb as one polygon per segment (thigh and shin, upper arm and forearm)."""
    return [capsule(chain[i][:2], chain[i + 1][:2], chain[i][2], chain[i + 1][2]) for i in range(len(chain) - 1)]


def circle(cx, cy, r, n=28):
    return [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]


def rrect(x0, y0, x1, y1, r, n=8):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts


def mixc(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def lum(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


# ------------------------------------------------------------------ canvas

class Canvas:
    """One side of the print at SS times the base resolution.  Shapes are in print
    pixels as seen from the front; the back is drawn mirrored."""

    def __init__(self, mirror: bool, seed: int = 0):
        self.mirror = mirror
        self.h, self.w = H * SS, W * SS
        self.k = SS
        self.rgb = np.zeros((self.h, self.w, 3), np.float32)
        self.person = np.zeros((self.h, self.w), bool)
        self.relief = np.zeros((self.h, self.w), np.float32)
        self.rng = np.random.default_rng(seed)

    def P(self, x, y):
        X = x * self.k
        return (self.w - X if self.mirror else X), y * self.k

    def mask(self, *polys) -> np.ndarray:
        im = Image.new("L", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        for poly in polys:
            d.polygon([self.P(*p) for p in poly], fill=255)
        return np.asarray(im) > 127

    def modelled(self, m, roundness=1.0, gloss=0.06, amb=0.45):
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        r = max(float(dist.max()), 1.0)
        turn = min(r, 22 * self.k) * roundness
        hgt = np.sqrt(np.clip(dist / turn, 0, 1)) * turn
        hgt = cv2.GaussianBlur(hgt, (0, 0), max(1.0, turn * 0.25))
        gy, gx = np.gradient(hgt)
        if self.mirror:
            gx = -gx                       # the light stays upper left on the back as well
        n = np.dstack([-gx, -gy, np.ones_like(hgt)])
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        lam = np.clip(n @ LIGHT, 0, 1) / LIGHT[2]
        half = LIGHT + np.array([0, 0, 1.0])
        half /= np.linalg.norm(half)
        spec = np.clip(n @ half, 0, 1) ** 24 * gloss
        f = amb + (1.0 - amb) * np.clip(lam, 0, 1.25)
        f = f * (1 - 0.28 * np.exp(-dist / (2.0 * self.k)))
        return np.dstack([f, f, f]) + spec[..., None], dist, r

    def texture(self, kind, shape):
        h, w = shape
        k = self.k

        def noise(sx, sy=None):
            n = cv2.GaussianBlur(self.rng.standard_normal((h, w)).astype(np.float32), (0, 0),
                                 sigmaX=sx * k, sigmaY=(sy or sx) * k)
            return n / (n.std() + 1e-6)
        if kind == "mesh":                 # jersey mesh / knit
            return 0.025 * noise(1.0) + 0.03 * noise(10)
        if kind == "satin":
            return 0.05 * noise(2.5, 22) + 0.02 * noise(1.0)
        if kind == "leather":
            return 0.06 * noise(0.9) + 0.05 * noise(6)
        if kind == "shell":
            return 0.015 * noise(8)
        return np.zeros((h, w), np.float32)

    def part(self, polys, color, roundness=1.0, gloss=0.06, lift=0.6, clip=None, amb=0.45, texture=None,
             shadow=0.0, person=True):
        m = self.mask(*polys)
        if clip is not None:
            m &= clip
        if not m.any():
            return m
        ys, xs = np.nonzero(m)
        pad = int(8 * self.k)
        y0, y1 = max(0, ys.min() - pad), min(self.h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(self.w, xs.max() + pad + 1)
        mm = m[y0:y1, x0:x1]
        base = np.empty((y1 - y0, x1 - x0, 3), np.float32)
        base[:] = np.array(color, np.float32) / 255
        if texture:
            base *= 1 + self.texture(texture, mm.shape)[..., None]
        f, dist, r = self.modelled(mm, roundness, gloss, amb)
        sub = self.rgb[y0:y1, x0:x1]
        if shadow:
            self.cast(mm, (y0, y1, x0, x1), shadow)
        sub[mm] = np.clip(base[mm] * f[mm], 0, 1.1)
        if person:
            self.person[y0:y1, x0:x1] |= mm
        if lift:
            dome = np.sqrt(np.clip(dist / min(r, 30 * self.k), 0, 1)) * lift
            self.relief[y0:y1, x0:x1][mm] = dome[mm]
        return m

    def cast(self, mm, box, amount, reach=1.0):
        y0, y1, x0, x1 = box
        k = self.k
        dx = (-2.5 if self.mirror else 2.5) * k * reach
        M = np.float32([[1, 0, dx], [0, 1, 3.5 * k * reach]])
        sh = cv2.warpAffine(mm.astype(np.float32), M, (x1 - x0, y1 - y0))
        sh = cv2.GaussianBlur(sh, (0, 0), 3.5 * k * reach) * (~mm) * self.person[y0:y1, x0:x1]
        self.rgb[y0:y1, x0:x1] *= 1 - (amount * sh)[..., None]

    def shade(self, layer, amount, color=(0, 0, 0)):
        a = layer * amount
        self.rgb = self.rgb * (1 - a[..., None]) + np.array(color, np.float32)[None, None] / 255 * a[..., None]

    def line(self, pts, width, color, alpha=1.0, blur=0.6, clip=None):
        im = Image.new("L", (self.w, self.h), 0)
        ImageDraw.Draw(im).line([self.P(*p) for p in pts], fill=255, width=max(1, int(width * self.k)), joint="curve")
        a = cv2.GaussianBlur(np.asarray(im).astype(np.float32) / 255, (0, 0), blur * self.k) * alpha
        if clip is not None:
            a *= clip
        self.shade(a, 1.0, color)
        return a

    def text(self, s, font_path, size, center, fill, stroke=None, stroke_w=0, clip=None, max_w=None,
             arc=0.0, squeeze=1.0):
        """Text centred at a point (never mirrored), squeezed across (squeeze < 1: turned away
        from you, round his body), bent into an arch (arc: pixels the middle rises)."""
        font = ImageFont.truetype(str(font_path), int(size * self.k))
        probe = ImageDraw.Draw(Image.new("L", (8, 8)))
        box = probe.textbbox((0, 0), s, font=font, stroke_width=int(stroke_w * self.k))
        tw, th = box[2] - box[0], box[3] - box[1]
        if max_w and tw * squeeze > max_w * self.k:
            return self.text(s, font_path, size * max_w * self.k / (tw * squeeze), center, fill, stroke, stroke_w,
                             clip, None, arc, squeeze)
        pad = 8 + int(abs(arc) * self.k)
        layer = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((pad - box[0], pad - box[1]), s, font=font, fill=fill,
                                   stroke_width=int(stroke_w * self.k), stroke_fill=stroke)
        arr = np.asarray(layer).astype(np.float32) / 255
        if arc:
            hh, ww = arr.shape[:2]
            u = (np.arange(ww) - ww / 2) / (ww / 2)
            shift = (arc * self.k * (1 - u ** 2)).astype(np.float32)
            mx, my = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
            arr = cv2.remap(arr, mx, my + shift[None, :] - arc * self.k, cv2.INTER_LINEAR)
        if squeeze != 1.0:
            arr = cv2.resize(arr, (max(1, int(arr.shape[1] * squeeze)), arr.shape[0]), interpolation=cv2.INTER_AREA)
        cx, cy = self.P(*center)
        full = np.zeros((self.h, self.w, 4), np.float32)
        hh, ww = arr.shape[:2]
        xa, ya = int(cx - ww / 2), int(cy - hh / 2)
        xs0, ys0 = max(0, -xa), max(0, -ya)
        xb, yb = min(self.w, xa + ww), min(self.h, ya + hh)
        full[ya + ys0:yb, xa + xs0:xb] = arr[ys0:ys0 + yb - ya - ys0, xs0:xs0 + xb - xa - xs0]
        a = full[..., 3:4]
        if clip is not None:
            a = a * clip[..., None]
        shade = np.clip(self.rgb.mean(axis=2, keepdims=True) / (self.rgb[self.person].mean() + 1e-6), 0.65, 1.08)
        self.rgb = self.rgb * (1 - a) + full[..., :3] * shade * a
        return a[..., 0]


# ------------------------------------------------------------ the runner

def kit_colours(lk: dict, year: int):
    jersey, number, trim = hex_rgb(lk["jersey"]), hex_rgb(lk["number"]), hex_rgb(lk["trim"])
    pants, helmet = hex_rgb(lk["pants"]), hex_rgb(lk["helmet"])
    stripe = hex_rgb(lk["stripe"]) if lk.get("stripe") else None
    socks = hex_rgb(lk.get("socks") or lk["jersey"])
    if year >= COLOUR_MASK_FROM:
        mask = (232, 232, 228) if lum(helmet) < 90 else (44, 42, 42)
    else:
        mask = (150, 150, 146)
    return jersey, number, trim, pants, helmet, stripe, socks, mask


def paint_side(lk: dict, number: str, name: str, year: int, league: str, back: bool, seed: int = 0) -> Canvas:
    c = Canvas(mirror=back, seed=seed)
    jersey, numc, trim, pants, helmet, stripe, socks, mask = kit_colours(lk, year)
    leather = bool(lk.get("leather"))
    glove = mixc(jersey, (20, 20, 20), 0.55) if year >= 1975 else mixc(jersey, (30, 30, 30), 0.3)
    sleeve = mixc(jersey, (0, 0, 0), 0.12)               # the sleeve turned from the light

    # the far side first (behind him from the front; on the back, it is the near side, so last)
    def far_arm():
        segs = limb(ARM_FAR)
        c.part(segs[:1], sleeve, texture="mesh", shadow=0.25)
        c.part(segs[1:], sleeve, texture="mesh", shadow=0.2)
        c.part([circle(*FIST_FAR)], glove, roundness=1.2, gloss=0.08)

    def far_leg():
        segs = limb(LEG_FAR)
        c.part(segs[:1], pants, texture="satin", shadow=0.2)
        c.part(segs[1:], socks, texture="mesh", shadow=0.2)
        c.part([FOOT_FAR], SHOE, gloss=0.18, roundness=0.7)

    def near_leg():
        segs = limb(LEG_NEAR)
        c.part(segs[:1], pants, texture="satin", shadow=0.3)
        c.part(segs[1:], socks, texture="mesh", shadow=0.25)
        c.part([FOOT_NEAR], SHOE, gloss=0.18, roundness=0.7, shadow=0.2)

    def near_arm():
        segs = limb(ARM_NEAR)
        um = c.part(segs[:1], jersey, texture="mesh", shadow=0.35)
        if trim != jersey and year >= 1940:          # stripes round the sleeve
            (x0, y0, r0), (x1, y1, _) = ARM_NEAR[0], ARM_NEAR[1]
            for t in SLEEVE_BANDS:
                cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                nx, ny = -(y1 - y0), (x1 - x0)
                L = np.hypot(nx, ny)
                nx, ny = nx / L * 40, ny / L * 40
                c.line([(cx - nx, cy - ny), (cx + nx, cy + ny)], 9, trim, 0.95, clip=um)
        c.part(segs[1:], jersey, texture="mesh", shadow=0.3)
        c.part([circle(*FIST_NEAR)], glove, roundness=1.2, gloss=0.08, shadow=0.25)

    if not back:
        far_arm()
        far_leg()
    else:
        near_arm()
        near_leg()
    # pants and the jersey with its shoulder pads
    c.part([PANTS], pants, texture="satin", shadow=0.2)
    c.part([BELT], mixc(pants, (20, 20, 20), 0.5), lift=0.1)
    tm = c.part([TORSO], jersey, texture="mesh", shadow=0.3)
    pm = c.part([PADS], jersey, texture="mesh", roundness=1.3, shadow=0.35)
    body = tm | pm
    # the number: on his chest from the front, on his back from behind
    if number:
        if not back:
            c.text(number, FONTS / "Graduate-Regular.ttf", 92 if len(number) < 2 else 78, CHEST_NUM, numc,
                   stroke=trim if trim != numc else None, stroke_w=2.2, clip=body, squeeze=0.82)
        else:
            c.text(number, FONTS / "Graduate-Regular.ttf", 120 if len(number) < 2 else 100, BACK_NUM, numc,
                   stroke=trim if trim != numc else None, stroke_w=2.6, clip=body, squeeze=0.9)
            if year >= NAMES_FROM.get(league, 1970) and name:
                c.text(name.upper(), FONTS / "Anton-Regular.ttf", 36, NAME_AT, numc, clip=body, max_w=100, arc=6)
    # folds: a few soft shadows in the jersey and pants
    for pts, w, a in ((lean([(380, 300), (400, 360), (404, 420)]), 14, 0.18), (lean([(470, 300), (474, 360)]), 10, 0.14),
                      ([(400, 470), (430, 500)], 10, 0.16)):
        c.line(pts, w, (0, 0, 0), a, blur=5, clip=body | c.mask(PANTS))

    if not back:
        near_leg()
        near_arm()
    else:
        far_leg()
        far_arm()

    # the helmet: leather before 1950, a painted shell after, its stripe; the face in its shade
    hm = c.part([HELMET], helmet, roundness=1.4, gloss=0.05 if leather else 0.22, amb=0.42,
                texture="leather" if leather else "shell", shadow=0.35)
    if leather:                                         # the seams and the ear flap of a leather helmet
        seam = mixc(helmet, (0, 0, 0), 0.5)
        c.line(catmull(lean([(404, 64), (440, 60), (478, 80)]), closed=False, n=6), 3, seam, 0.8, clip=hm)
        c.line(catmull(lean([(386, 100), (420, 90), (470, 96)]), closed=False, n=6), 3, seam, 0.7, clip=hm)
        c.line(catmull(lean([(394, 76), (392, 120), (404, 168)]), closed=False, n=6), 3, seam, 0.6, clip=hm)
        ex, ey = lean([(432, 140)])[0]
        c.part([circle(ex, ey, 26)], mixc(helmet, (0, 0, 0), 0.15), roundness=1.2, clip=hm, lift=0.2)
    elif stripe is not None:
        c.line(catmull(STRIPE, closed=False, n=6), 13, stripe, 0.95, blur=0.7, clip=hm)
    if not back:
        fm = c.part([FACE], SHADE_FACE, roundness=0.8, gloss=0.02, amb=0.55, lift=0.3)
        # the helmet's brow throws his eyes into shadow
        fx, fy = FACE_AT
        c.line([(fx - 18, fy - 12), (fx + 24, fy - 16)], 10, (20, 16, 14), 0.55, blur=3, clip=fm)
        if not leather:
            ear = circle(*EAR_HOLE)
            c.part([ear], mixc(helmet, (0, 0, 0), 0.6), lift=0.0, roundness=0.5, clip=hm)
        if year >= MASK_FROM and not leather:
            fx, fy = FACE_AT
            if year < CAGE_FROM:      # a single bar across, from the helmet's sides
                bars = [[(fx - 22, fy + 12), (fx + 12, fy + 20), (fx + 32, fy + 16)]]
            else:                     # a cage: two bars round the front, an upright at the front
                bars = [[(fx - 24, fy + 2), (fx + 14, fy + 6), (fx + 34, fy + 2)],
                        [(fx - 22, fy + 24), (fx + 12, fy + 30), (fx + 32, fy + 26)],
                        [(fx + 34, fy - 4), (fx + 36, fy + 14), (fx + 32, fy + 30)]]
            for b in bars:
                c.line(catmull(b, closed=False, n=6), 6, mask, 1.0, blur=0.6)
                c.line([(p[0] - 1, p[1] - 1.5) for p in catmull(b, closed=False, n=6)], 2,
                       mixc(mask, (255, 255, 255), 0.5), 0.6, blur=0.5)
    else:
        # behind: the back of the shell, a little of the mask's edge past his cheek
        if year >= MASK_FROM and not leather:
            fx, fy = FACE_AT
            c.line([(fx + 26, fy + 6), (fx + 32, fy + 28)], 5, mask, 0.9, blur=0.6)
    # his number on the helmet's side? (not on a tin figure: too small); a highlight on the shell
    if not leather:
        hl = c.mask(catmull(lean([(400, 84), (420, 70), (446, 66), (430, 78), (410, 92)]))) & hm
        c.shade(cv2.GaussianBlur(hl.astype(np.float32), (0, 0), 3 * c.k), 0.35, (255, 255, 255))
    return c


# ------------------------------------------------------------ the plate

def plate_mask(back: bool) -> np.ndarray:
    """The die: the runner closed up and given a margin, and the tab along the bottom."""
    lk = {"jersey": "#888888", "number": "#ffffff", "trim": "#aaaaaa", "pants": "#444444", "helmet": "#666666"}
    a = paint_side(lk, "00", "NAME", 1990, "nfl", back=back)
    k = a.k
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(60 * k) | 1,) * 2)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(26 * k) | 1,) * 2)
    p = cv2.morphologyEx(a.person.astype(np.uint8), cv2.MORPH_CLOSE, close)
    p = cv2.dilate(p, grow) > 0
    tab = a.mask(rrect(*TAB, 6))
    plate = p | tab
    plate = cv2.morphologyEx(plate.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(18 * k) | 1,) * 2)) > 0
    plate = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 2 * k) > 0.5
    plate[int(TAB_BOT * k):] = False
    return plate


@lru_cache(maxsize=2)
def plate_cached(back: bool) -> np.ndarray:
    return plate_mask(back)


@lru_cache(maxsize=2)
def wear_masks(back: bool):
    """Where the enamel has chipped off the margin: (bare tin, rust), 0..1, shared."""
    plate = plate_cached(back)
    h, w = plate.shape
    rng = np.random.default_rng(11 if back else 7)
    k = SS
    dist = cv2.distanceTransform(plate.astype(np.uint8), cv2.DIST_L2, 5) / k

    def noise(sig):
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sig * k)
        return n / (n.std() + 1e-6)
    low = (np.arange(h, dtype=np.float32)[:, None] / k > GROUND - 30).astype(np.float32)
    score = noise(2.0) * 0.5 + noise(7.0) * 0.8 + np.exp(-dist / 6.0) * (0.5 + 1.6 * low)
    chips = np.clip((score - 2.5) * 2.5, 0, 1) * plate
    rust = chips * np.clip(noise(3.0) * 0.8 + low * 0.6 - 0.2, 0, 1)
    return np.clip(chips - rust, 0, 1), rust


def finish(c: Canvas, back: bool) -> Image.Image:
    """The plate in white enamel round the runner, his contour, the die-cut edge, the wear,
    the print's grain; alpha is the plate."""
    plate = plate_cached(back)
    rgb = c.rgb.copy()
    margin = plate & ~c.person
    rgb[margin] = np.array(WHITE, np.float32) / 255
    near = cv2.GaussianBlur(c.person.astype(np.float32), (0, 0), 5 * c.k)
    tint = (0.22 * near * margin)[..., None]
    rgb = rgb * (1 - tint) + np.array((150, 160, 178), np.float32) / 255 * tint
    ring = cv2.dilate(c.person.astype(np.uint8), np.ones((3, 3), np.uint8)) & ~c.person
    ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 0.7 * c.k)[..., None]
    rgb = rgb * (1 - 0.6 * ring) + np.array(INK, np.float32) / 255 * 0.6 * ring
    dist = cv2.distanceTransform(plate.astype(np.uint8), cv2.DIST_L2, 5)
    lip = (np.exp(-dist / (2.5 * c.k)) * plate)[..., None]
    rgb = rgb * (1 - 0.35 * lip) + np.array((120, 122, 128), np.float32) / 255 * 0.35 * lip
    tin, rust = wear_masks(back)
    rgb = rgb * (1 - rust[..., None]) + np.array(RUST, np.float32) / 255 * rust[..., None]
    rgb = rgb * (1 - tin[..., None]) + np.array(TIN, np.float32) / 255 * tin[..., None]
    g = cv2.resize(cv2.GaussianBlur(c.rng.normal(0, 1, (c.h // 8, c.w // 8)).astype(np.float32), (0, 0), 2), (c.w, c.h))
    rgb = np.clip(rgb * (1 + 0.035 * g[..., None]) + c.rng.normal(0, 0.01, (c.h, c.w, 1)).astype(np.float32), 0, 1)
    rgba = np.dstack([rgb * plate[..., None], plate.astype(np.float32)]) * 255
    return Image.fromarray(rgba.astype(np.uint8), "RGBA").resize((W, H), Image.LANCZOS)


def silhouette() -> dict:
    """The plate's outline in metres: x along the base from its centre, z up from the board."""
    a = cv2.resize(plate_cached(False).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 127
    cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.8, True)[:, 0, :].astype(float)
    py0 = TAB_BOT + LIFT * PX_PER_M
    pts = [((x - PIVOT_X) / PX_PER_M, (py0 - y) / PX_PER_M) for x, y in c]
    xs = [p[0] for p in pts]
    return {"points": pts, "px_per_m": PX_PER_M, "pivot_px": [PIVOT_X, py0], "canvas": [W, H],
            "extent_x": [min(xs), max(xs)], "height": max(p[1] for p in pts), "base_h": BASE_H,
            "face": [(FACE_AT[0] - PIVOT_X) / PX_PER_M, (py0 - FACE_AT[1]) / PX_PER_M],
            "chest": [(CHEST_NUM[0] - PIVOT_X) / PX_PER_M, (py0 - CHEST_NUM[1]) / PX_PER_M]}


def shared_maps():
    lk = {"jersey": "#888888", "number": "#ffffff", "trim": "#aaaaaa", "pants": "#444444", "helmet": "#666666"}
    rel, wear = [], []
    for back in (False, True):
        c = paint_side(lk, "00", "NAME", 1990, "nfl", back=back)
        plate = plate_cached(back)
        r = cv2.GaussianBlur(c.relief * plate + plate * 0.12, (0, 0), 2.0 * c.k)
        rel.append(cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA))
        tin, _ = wear_masks(back)
        wear.append(cv2.resize(tin, (W, H), interpolation=cv2.INTER_AREA))
    rel = np.hstack(rel)
    rel = (rel - rel.min()) / (np.ptp(rel) + 1e-6)
    Image.fromarray((rel * 255).astype(np.uint8)).save(ASSETS / "fig_relief.png")
    Image.fromarray((np.clip(np.hstack(wear), 0, 1) * 255).astype(np.uint8)).save(ASSETS / "fig_wear.png")


# ------------------------------------------------------------ the name tag

def card(lk: dict, name: str, number: str, abbrev: str) -> Image.Image:
    """Name tag: a team block with the number and the club, the name as big as it will go,
    and a box on the right left blank for the live rating (with the age under it)."""
    cw, ch = CARD_PX
    jersey, numc, trim = hex_rgb(lk["jersey"]), hex_rgb(lk["number"]), hex_rgb(lk["trim"])
    paper = np.full((ch, cw, 3), (243, 236, 216), np.float32)
    rng = np.random.default_rng(int(hashlib.md5(name.encode()).hexdigest()[:6], 16))
    paper += rng.normal(0, 2.5, paper.shape)
    im = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    bw = 206
    d.rectangle([0, 0, bw, ch], fill=jersey)
    d.rectangle([bw, 0, bw + 9, ch], fill=trim)
    d.rectangle([bw + 9, 0, bw + 14, ch], fill=numc)
    fnum = ImageFont.truetype(str(FONTS / "Graduate-Regular.ttf"), 112 if len(number) < 2 else 96)
    d.text((bw / 2, 104), number, font=fnum, fill=numc, anchor="mm", stroke_width=4,
           stroke_fill=trim if trim != numc else jersey)
    fab = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), 44)
    d.text((bw / 2, 208), abbrev, font=fab, fill=numc, anchor="mm")
    box_x0 = 822
    size = 190
    while size > 50:
        fn = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), size)
        bb = d.textbbox((0, 0), name, font=fn)
        if bb[2] - bb[0] <= box_x0 - bw - 54 and bb[3] - bb[1] <= ch - 46:
            break
        size -= 4
    bb = d.textbbox((0, 0), name, font=fn)
    d.text((bw + 32 - bb[0], ch / 2 - (bb[1] + bb[3]) / 2), name, font=fn, fill=(26, 24, 22))
    d.rounded_rectangle([box_x0, 14, cw - 14, ch - 14], radius=18, fill=(250, 246, 232), outline=(26, 24, 22), width=6)
    d.rectangle([0, 0, cw - 1, ch - 1], outline=(26, 24, 22), width=6)
    return im


# ------------------------------------------------------------ all of them

def paint_look(job):
    pid, lid, lk, number, last, card_name, year, league = job
    seed = int(hashlib.md5(f"{pid}{lid}".encode()).hexdigest()[:6], 16)
    sheet = Image.new("RGBA", (2 * W, H))
    for i, back in enumerate((False, True)):
        c = paint_side(lk, number, last, year, league, back=back, seed=seed + i)
        sheet.paste(finish(c, back), (i * W, 0))
    safe = pid.replace(":", "_")
    sheet.save(ASSETS / f"fig_{safe}_{lid}.png")
    card(lk, card_name, number, lk.get("abbr", "")).save(ASSETS / f"card_{safe}_{lid}.png")
    return pid


def main(only=None):
    from multiprocessing import Pool
    race = json.loads((OUT / "race.json").read_text())
    ratings_league = {}
    try:
        import pandas as pd
        r = pd.read_csv(OUT / "ratings.csv", usecols=["season", "player_id", "league"])
        ratings_league = {(p, s): lg for p, s, lg in zip(r.player_id, r.season, r.league)}
    except Exception:
        pass
    ASSETS.mkdir(parents=True, exist_ok=True)
    sil = silhouette()
    (ASSETS / "silhouette.json").write_text(json.dumps(sil))
    print(f"plate {sil['extent_x'][0]:.4f}..{sil['extent_x'][1]:.4f} m along x, {sil['height']:.4f} m tall")
    shared_maps()
    jobs = []
    for pid, p in race["players"].items():
        if only and pid not in only:
            continue
        for _, team, season, lid in p["swaps"]:
            lk = p["looks"][lid]
            league = ratings_league.get((pid, season), "nfl")
            jobs.append((pid, lid, lk, str(p["number"] or ""), p["last"], p.get("card") or p["last"], season, league))
    jobs = list({(j[0], j[1]): j for j in jobs}.values())
    with Pool() as pool:
        for i, _ in enumerate(pool.imap_unordered(paint_look, jobs), 1):
            if i % 25 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"{len(jobs)} figure prints in {ASSETS}")


def sample(out=None):
    from team_colors import look
    ASSETS.mkdir(parents=True, exist_ok=True)
    tiles = []
    for team, s, num, last in [("Green Bay Packers", 1942, "14", "HUTSON"), ("Cleveland Browns", 1963, "32", "BROWN"),
                               ("Chicago Bears", 1977, "34", "PAYTON"), ("Dallas Cowboys", 1995, "22", "SMITH"),
                               ("San Francisco 49ers", 1989, "80", "RICE"), ("Kansas City Chiefs", 2022, "87", "KELCE")]:
        lk = look(team, s)
        for back in (False, True):
            tiles.append(finish(paint_side(lk, num, last, s, "nfl", back), back))
    sheet = Image.new("RGBA", (W * 6, H * 2), (110, 120, 110, 255))
    for i, t in enumerate(tiles):
        sheet.alpha_composite(t, ((i // 2) * W, (i % 2) * H))
    sheet.convert("RGB").resize((W * 3, H)).save(out or ASSETS / "sample_figures.png")
    print("samples written")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--sample":
        sample(sys.argv[2] if len(sys.argv) > 2 else None)
    elif len(sys.argv) > 2 and sys.argv[1] == "--only":
        main(set(sys.argv[2].split(",")))
    else:
        main()
