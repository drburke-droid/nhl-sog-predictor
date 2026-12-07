"""
Paint the plastic figures and their name tags.

The figures are flat moulded plastic pieces, painted by hand in the spirit of the
old vibrating-football men: one mould per film, many paint jobs.  The mould is
plain and sturdy rather than anatomical, with sloping shoulders and arms kept
close to the body, the whole man leaning into his run:

  * rb, the running backs: a back in full stride, three-quarters on, arms pumping,
    the near leg driving off the ground behind him and the far knee coming through;
  * wr, the receivers: the same stride with both hands out in front of the chest,
    where the ball is thrown to him (BALL_AT).

The plate stands in a plastic base (built in Blender) by a tab along its bottom
edge.  The paint is the toy's: flat team colours, softly shaded as if over a
rounded moulding, the edge of the piece painted too, and worn through to the
cream plastic on the high spots.

The front is his chest side: the face in the shade of the helmet and its mask,
the number on his chest.  The back is the mirror image of the plate, his back:
the number (and, from 1970, or 1960 in the AFL, the name above it).  The kit
follows the era: a leather helmet and canvas pants before 1950, no face mask
until 1955, a single bar to 1962, a cage after; bare hands before 1975.

    python greatest_race_football/figures.py --position rb|wr  ->  out/assets_<position>/
        silhouette.json        the plate's outline (metres, origin at the base's centre on the board),
                               and where the ball sits in his hands
        fig_<id>_<look>.png    front | back, 2 x W x H
        fig_relief.png         the moulding's relief, front | back (shared)
        fig_wear.png           where the paint is worn to the plastic, front | back (shared)
                           ->  out/assets/card_<id>_<look>.png   the name tags, CARD_PX
    python greatest_race_football/figures.py --position wr --sample   ->  out/assets_wr/sample_figures.png
    python greatest_race_football/figures.py --position rb --only <id>,<id>   just those players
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
ASSETS = OUT / "assets"           # shared: the name tags


def assets(kind: str) -> Path:
    """Each film's figure prints: out/assets_rb/, out/assets_wr/."""
    d = OUT / f"assets_{kind}"
    d.mkdir(parents=True, exist_ok=True)
    return d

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
PLASTIC = (226, 214, 188)        # the bare moulding, where the paint has rubbed off
SHADE_FACE = (92, 70, 60)        # his face, in the shade of his helmet
SHOE = (30, 28, 27)
LIGHT = np.array([-0.42, -0.52, 0.74])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
MASK_FROM, CAGE_FROM, COLOUR_MASK_FROM = 1955, 1963, 1985
NAMES_FROM = {"nfl": 1970, "afl": 1960}
CARD_PX = (1040, 256)            # 0.13 x 0.032 m (build_scene: CARD_W, CARD_H)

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


# ---------------------------------------------------------------- the pose
# print pixels, front view: he runs to the right, his right (near) side toward you, leaning into it.
# Drawn like the moulded men of the old electric football games: compact, the shoulder pads
# inside the line of the jersey, the stride short enough to stand on a base.

BALL_R = {"rb": 0.0085, "wr": 0.0048}   # the ball's half-width, metres (race.py and Blender agree)
BALL_LONG = 1.7                          # its half-length, in half-widths
BALL_TILT = 20                           # degrees nose-up, held in his hands
BALL_AT = (606, 262)                     # where the receiver holds it, print pixels


def tilt(pts, by=34, top=100, bottom=470):
    """Lean him into it: shift the upper body forward, by pixels at the head, nothing at the hips."""
    out = []
    for q in pts:
        x, y = q[0], q[1]
        out.append((x + by * float(np.clip((bottom - y) / (bottom - top), 0, 1)), y, *q[2:]))
    return out


def pose(kind: str = "rb") -> dict:
    """The shapes of one pose: 'rb' pumps his arms; 'wr' holds his hands out for the ball."""
    T = lambda pts: tilt(pts)
    p = {
        "HELMET": T(catmull([(430, 122), (440, 88), (466, 68), (498, 64), (526, 74), (544, 96), (550, 124),
                             (544, 152), (526, 172), (500, 182), (470, 180), (446, 166)])),
        "FACE": T(catmull([(512, 124), (540, 118), (552, 134), (550, 160), (538, 178), (516, 180), (504, 164),
                           (504, 140)])),
        "EAR_HOLE": (*T([(486, 136)])[0], 9),
        "STRIPE": T([(547, 104), (530, 78), (500, 66), (468, 70), (444, 88), (434, 110)]),
        "FACE_AT": T([(524, 148)])[0],
        # the jersey over the pads: a rounded top, the chest out front, tapering to the waist
        "TORSO": T(catmull([(426, 210), (452, 188), (492, 182), (526, 192), (548, 220), (552, 264), (536, 322),
                            (512, 384), (494, 440), (440, 450), (392, 440), (386, 382), (394, 302), (406, 240)])),
        "COLLAR": T(catmull([(464, 190), (492, 182), (516, 190), (494, 202)])),
        "PANTS": catmull([(388, 428), (446, 436), (496, 434), (520, 474), (520, 510), (476, 526), (420, 534),
                          (376, 526), (366, 474)]),
        "BELT": [(386, 428), (496, 434), (498, 448), (384, 444)],
        # legs: (joint, joint, radius); the near one drives off behind him, the far knee comes through
        "LEG_NEAR": [(404, 492, 46), (340, 600, 33), (280, 692, 22)],
        "FOOT_NEAR": catmull([(262, 690), (292, 684), (312, 712), (336, 742), (334, 760), (300, 760),
                              (274, 730), (256, 706)]),
        "LEG_FAR": [(472, 488, 44), (570, 532, 32), (560, 640, 21)],
        "FOOT_FAR": catmull([(546, 634), (574, 630), (596, 650), (620, 674), (614, 688), (578, 684),
                             (548, 658)]),
        "CHEST_NUM": T([(446, 372)])[0],
        "BACK_NUM": T([(484, 320)])[0],
        "NAME_AT": T([(494, 254)])[0],
        "SLEEVE_BANDS": (0.62, 0.78),
    }
    if kind == "wr":       # hands out in front of his chest, for the ball (BALL_AT is already leant)
        bx, by = BALL_AT
        p.update({
            "ARM_NEAR": T([(486, 236, 33), (514, 316, 26)]) + [(bx - 28, by + 38, 21)],
            "FIST_NEAR": (bx - 26, by + 40, 21),
            "ARM_FAR": T([(446, 228, 29), (492, 300, 23)]) + [(bx - 34, by - 30, 19)],
            "FIST_FAR": (bx - 32, by - 32, 20),
        })
    else:                  # pumping: the near arm forward, the far one back
        p.update({
            "ARM_NEAR": T([(486, 236, 33), (508, 324, 26), (566, 294, 21)]),
            "FIST_NEAR": T([(574, 288, 22)])[0],
            "ARM_FAR": T([(440, 232, 29), (396, 302, 23), (388, 368, 20)]),
            "FIST_FAR": T([(388, 380, 20)])[0],
        })
    return p


TAB = (250, GROUND - 4, 620, TAB_BOT)       # the tab along the bottom, into the base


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


def paint_side(lk: dict, number: str, name: str, year: int, league: str, back: bool, seed: int = 0,
               kind: str = "rb") -> Canvas:
    P = pose(kind)
    c = Canvas(mirror=back, seed=seed)
    jersey, numc, trim, pants, helmet, stripe, socks, mask = kit_colours(lk, year)
    leather = bool(lk.get("leather"))
    glove = mixc(jersey, (20, 20, 20), 0.55) if year >= 1975 else (150, 112, 86)   # bare hands before gloves
    sleeve = mixc(jersey, (0, 0, 0), 0.14)               # the far sleeve, turned from the light
    pants_far = mixc(pants, (0, 0, 0), 0.12)
    socks_far = mixc(socks, (0, 0, 0), 0.14)
    paint = dict(roundness=0.8, gloss=0.10, amb=0.55)    # moulded and painted: firm, not puffed up

    def arm(chain, fist, colour, near):
        segs = limb(chain)
        um = c.part(segs[:1], colour, texture="mesh", shadow=0.3 if near else 0.2, **paint)
        if near and trim != jersey and year >= 1940:      # stripes round the sleeve
            (x0, y0, _), (x1, y1, _) = chain[0], chain[1]
            for t in P["SLEEVE_BANDS"]:
                cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                nx, ny = -(y1 - y0), (x1 - x0)
                L = np.hypot(nx, ny)
                nx, ny = nx / L * 40, ny / L * 40
                c.line([(cx - nx, cy - ny), (cx + nx, cy + ny)], 8, trim, 0.95, clip=um)
        c.part(segs[1:], colour, texture="mesh", shadow=0.25 if near else 0.15, **paint)
        c.part([circle(*fist)], glove if near else mixc(glove, (0, 0, 0), 0.12), roundness=1.0, gloss=0.08,
               amb=0.55, shadow=0.2)

    def leg(chain, foot, trunks, hose, near):
        segs = limb(chain)
        tm = c.part(segs[:1], trunks, texture="satin", shadow=0.25 if near else 0.15, **paint)
        hm = c.part(segs[1:], hose, texture="mesh", shadow=0.2, **paint)
        if trim != socks and year >= 1935:                # bands round the stockings
            (x0, y0, _), (x1, y1, _) = chain[1], chain[2]
            for t in (0.28, 0.40):
                cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
                nx, ny = -(y1 - y0), (x1 - x0)
                L = np.hypot(nx, ny)
                nx, ny = nx / L * 34, ny / L * 34
                c.line([(cx - nx, cy - ny), (cx + nx, cy + ny)], 7, trim if near else mixc(trim, (0, 0, 0), 0.14),
                       0.9, clip=hm)
        if near and stripe is not None and year >= 1950:  # the stripe down the side of the pants
            (x0, y0, _), (x1, y1, _) = chain[0], chain[1]
            c.line([(x0 + 6, y0 - 34), (x0 + (x1 - x0) * 0.86, y0 + (y1 - y0) * 0.86)], 7, stripe, 0.85, clip=tm)
        c.part([foot], SHOE, gloss=0.2, roundness=0.6, amb=0.5, shadow=0.15)

    near_arm = lambda: arm(P["ARM_NEAR"], P["FIST_NEAR"], jersey, True)
    far_arm = lambda: arm(P["ARM_FAR"], P["FIST_FAR"], sleeve, False)
    near_leg = lambda: leg(P["LEG_NEAR"], P["FOOT_NEAR"], pants, socks, True)
    far_leg = lambda: leg(P["LEG_FAR"], P["FOOT_FAR"], pants_far, socks_far, False)

    # the far side first (behind him from the front; on the back, it is the near side, so last)
    if not back:
        far_arm()
        far_leg()
    else:
        near_arm()
        near_leg()
    pm = c.part([P["PANTS"]], pants, texture="satin", shadow=0.2, **paint)
    c.part([P["BELT"]], mixc(pants, (20, 20, 20), 0.5), lift=0.1, amb=0.6)
    tm = c.part([P["TORSO"]], jersey, texture="mesh", shadow=0.3, **paint)
    c.part([P["COLLAR"]], mixc(jersey, trim, 0.6), lift=0.05, amb=0.6)
    # the pads under the jersey: a soft ridge over the near shoulder, not a shelf
    sx, sy, _ = P["ARM_NEAR"][0]
    c.line(catmull([(sx - 52, sy - 26), (sx - 20, sy - 44), (sx + 22, sy - 40), (sx + 46, sy - 16)], closed=False, n=6),
           16, (255, 255, 255), 0.10, blur=6, clip=tm)
    c.line(catmull([(sx - 56, sy - 10), (sx - 30, sy + 22), (sx + 4, sy + 34)], closed=False, n=6),
           12, (0, 0, 0), 0.16, blur=6, clip=tm)
    if number:
        if not back:
            c.text(number, FONTS / "Graduate-Regular.ttf", 64 if len(number) < 2 else 54, P["CHEST_NUM"], numc,
                   stroke=trim if trim != numc else None, stroke_w=2.2, clip=tm, squeeze=0.8)
        else:
            c.text(number, FONTS / "Graduate-Regular.ttf", 96 if len(number) < 2 else 80, P["BACK_NUM"], numc,
                   stroke=trim if trim != numc else None, stroke_w=2.6, clip=tm, squeeze=0.88)
            if year >= NAMES_FROM.get(league, 1970) and name:
                c.text(name.upper(), FONTS / "Anton-Regular.ttf", 32, P["NAME_AT"], numc, clip=tm, max_w=74, arc=4)
    # folds: a few soft shadows in the jersey and pants
    for pts, w, a in (([(430, 300), (440, 360), (446, 420)], 12, 0.14), ([(506, 300), (498, 360)], 9, 0.12),
                      ([(420, 470), (448, 500)], 9, 0.14)):
        c.line(pts, w, (0, 0, 0), a, blur=5, clip=tm | pm)

    if not back:
        near_leg()
        near_arm()
    else:
        far_leg()
        far_arm()

    # the helmet: leather before 1950, a painted shell after, its stripe; the face in its shade
    hm = c.part([P["HELMET"]], helmet, roundness=1.2, gloss=0.05 if leather else 0.22, amb=0.48,
                texture="leather" if leather else "shell", shadow=0.3)
    if leather:                                         # the seams and the ear flap of a leather helmet
        seam = mixc(helmet, (0, 0, 0), 0.5)
        c.line(catmull([(470, 72), (504, 66), (540, 84)], closed=False, n=6), 3, seam, 0.8, clip=hm)
        c.line(catmull([(448, 104), (488, 94), (536, 102)], closed=False, n=6), 3, seam, 0.7, clip=hm)
        c.line(catmull([(458, 80), (452, 124), (464, 168)], closed=False, n=6), 3, seam, 0.6, clip=hm)
        ex, ey, _ = P["EAR_HOLE"]
        c.part([circle(ex, ey, 24)], mixc(helmet, (0, 0, 0), 0.15), roundness=1.0, clip=hm, lift=0.2)
    elif stripe is not None:
        c.line(catmull(P["STRIPE"], closed=False, n=6), 12, stripe, 0.95, blur=0.7, clip=hm)
    fx, fy = P["FACE_AT"]
    if not back:
        fm = c.part([P["FACE"]], SHADE_FACE, roundness=0.8, gloss=0.02, amb=0.6, lift=0.3)
        c.line([(fx - 16, fy - 12), (fx + 22, fy - 16)], 9, (20, 16, 14), 0.5, blur=3, clip=fm)   # the brow's shade
        if not leather:
            c.part([circle(*P["EAR_HOLE"])], mixc(helmet, (0, 0, 0), 0.6), lift=0.0, roundness=0.5, clip=hm)
        if year >= MASK_FROM and not leather:
            if year < CAGE_FROM:      # a single bar across, from the helmet's sides
                bars = [[(fx - 20, fy + 12), (fx + 10, fy + 20), (fx + 28, fy + 16)]]
            else:                     # a cage: two bars round the front, an upright at the front
                bars = [[(fx - 22, fy + 2), (fx + 12, fy + 6), (fx + 30, fy + 2)],
                        [(fx - 20, fy + 22), (fx + 10, fy + 28), (fx + 28, fy + 24)],
                        [(fx + 30, fy - 4), (fx + 32, fy + 14), (fx + 28, fy + 28)]]
            for b in bars:
                c.line(catmull(b, closed=False, n=6), 6, mask, 1.0, blur=0.6)
                c.line([(q[0] - 1, q[1] - 1.5) for q in catmull(b, closed=False, n=6)], 2,
                       mixc(mask, (255, 255, 255), 0.5), 0.6, blur=0.5)
    elif year >= MASK_FROM and not leather:       # behind: a little of the mask's edge past his cheek
        c.line([(fx + 24, fy + 6), (fx + 30, fy + 26)], 5, mask, 0.9, blur=0.6)
    if not leather:                               # a highlight on the shell
        hl = c.mask(catmull([(466, 92), (486, 78), (512, 74), (496, 86), (476, 100)])) & hm
        c.shade(cv2.GaussianBlur(hl.astype(np.float32), (0, 0), 3 * c.k), 0.35, (255, 255, 255))
    return c


# ------------------------------------------------------------ the plate

GREY = {"jersey": "#888888", "number": "#ffffff", "trim": "#aaaaaa", "pants": "#444444", "helmet": "#666666"}


def plate_mask(back: bool, kind: str) -> np.ndarray:
    """The moulding: the man himself (small gaps closed, a hair proud of the paint), and the
    tab along the bottom that stands in the base."""
    a = paint_side(GREY, "00", "NAME", 1990, "nfl", back=back, kind=kind)
    k = a.k
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(16 * k) | 1,) * 2)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(5 * k) | 1,) * 2)
    p = cv2.morphologyEx(a.person.astype(np.uint8), cv2.MORPH_CLOSE, close)
    p = cv2.dilate(p, grow) > 0
    plate = p | a.mask(rrect(*TAB, 6))
    plate = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 1.2 * k) > 0.5
    plate[int(TAB_BOT * k):] = False
    return plate


@lru_cache(maxsize=4)
def plate_cached(back: bool, kind: str) -> np.ndarray:
    return plate_mask(back, kind)


@lru_cache(maxsize=4)
def wear_masks(back: bool, kind: str):
    """Where the paint has rubbed off the edges to the bare plastic, 0..1, shared."""
    plate = plate_cached(back, kind)
    h, w = plate.shape
    rng = np.random.default_rng(11 if back else 7)
    k = SS
    dist = cv2.distanceTransform(plate.astype(np.uint8), cv2.DIST_L2, 5) / k

    def noise(sig):
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sig * k)
        return n / (n.std() + 1e-6)
    score = noise(1.5) * 0.5 + noise(6.0) * 0.8 + np.exp(-dist / 4.0) * 1.4
    return np.clip((score - 2.6) * 2.5, 0, 1) * plate


def finish(c: Canvas, back: bool, kind: str) -> Image.Image:
    """The painted piece: a fine dark line where the colours meet the edge, paint rubbed to
    the cream plastic here and there, the brush's grain; alpha is the moulding."""
    plate = plate_cached(back, kind)
    rgb = c.rgb.copy()
    rim = plate & ~c.person                                  # the hair of moulding round him
    if rim.any():
        near = cv2.dilate(c.rgb, np.ones((5, 5), np.uint8))
        rgb[rim] = near[rim] * 0.7
    tab = c.mask(rrect(*TAB, 6)) & ~c.person
    rgb[tab] = np.array((52, 58, 50), np.float32) / 255     # the tab: a little painted turf
    dist = cv2.distanceTransform(plate.astype(np.uint8), cv2.DIST_L2, 5)
    edge = (np.exp(-dist / (1.6 * c.k)) * plate)[..., None]
    rgb = rgb * (1 - 0.45 * edge) + np.array(INK, np.float32) / 255 * 0.45 * edge
    wear = wear_masks(back, kind)[..., None]
    rgb = rgb * (1 - 0.8 * wear) + np.array(PLASTIC, np.float32) / 255 * 0.8 * wear
    g = cv2.resize(cv2.GaussianBlur(c.rng.normal(0, 1, (c.h // 8, c.w // 8)).astype(np.float32), (0, 0), 2), (c.w, c.h))
    rgb = np.clip(rgb * (1 + 0.03 * g[..., None]) + c.rng.normal(0, 0.008, (c.h, c.w, 1)).astype(np.float32), 0, 1)
    rgba = np.dstack([rgb * plate[..., None], plate.astype(np.float32)]) * 255
    return Image.fromarray(rgba.astype(np.uint8), "RGBA").resize((W, H), Image.LANCZOS)


def silhouette(kind: str) -> dict:
    """The piece's outline in metres: x along the base from its centre, z up from the board."""
    a = cv2.resize(plate_cached(False, kind).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 127
    cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.7, True)[:, 0, :].astype(float)
    py0 = TAB_BOT + LIFT * PX_PER_M
    m = lambda x, y: [(x - PIVOT_X) / PX_PER_M, (py0 - y) / PX_PER_M]
    pts = [tuple(m(x, y)) for x, y in c]
    xs = [p[0] for p in pts]
    P = pose(kind)
    return {"kind": kind, "points": pts, "px_per_m": PX_PER_M, "pivot_px": [PIVOT_X, py0], "canvas": [W, H],
            "extent_x": [min(xs), max(xs)], "height": max(p[1] for p in pts), "base_h": BASE_H,
            "face": m(*P["FACE_AT"]), "chest": m(*P["CHEST_NUM"]),
            "ball_r": BALL_R[kind], "ball_long": BALL_LONG, "ball_at": m(*BALL_AT), "ball_tilt": BALL_TILT}


def shared_maps(kind: str):
    rel, wear = [], []
    for back in (False, True):
        c = paint_side(GREY, "00", "NAME", 1990, "nfl", back=back, kind=kind)
        plate = plate_cached(back, kind)
        r = cv2.GaussianBlur(c.relief * plate + plate * 0.12, (0, 0), 2.0 * c.k)
        rel.append(cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA))
        wear.append(cv2.resize(wear_masks(back, kind), (W, H), interpolation=cv2.INTER_AREA))
    rel = np.hstack(rel)
    rel = (rel - rel.min()) / (np.ptp(rel) + 1e-6)
    d = assets(kind)
    Image.fromarray((rel * 255).astype(np.uint8)).save(d / "fig_relief.png")
    Image.fromarray((np.clip(np.hstack(wear), 0, 1) * 255).astype(np.uint8)).save(d / "fig_wear.png")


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
    pid, lid, lk, number, last, card_name, year, league, kind = job
    seed = int(hashlib.md5(f"{pid}{lid}".encode()).hexdigest()[:6], 16)
    sheet = Image.new("RGBA", (2 * W, H))
    for i, back in enumerate((False, True)):
        c = paint_side(lk, number, last, year, league, back=back, seed=seed + i, kind=kind)
        sheet.paste(finish(c, back, kind), (i * W, 0))
    safe = pid.replace(":", "_")
    sheet.save(assets(kind) / f"fig_{safe}_{lid}.png")
    card(lk, card_name, number, lk.get("abbr", "")).save(ASSETS / f"card_{safe}_{lid}.png")
    return pid


def main(kind: str, only=None):
    from multiprocessing import Pool
    race = json.loads((OUT / f"race_{kind}.json").read_text())
    ratings_league = {}
    try:
        import pandas as pd
        r = pd.read_csv(OUT / f"ratings_{kind}.csv", usecols=["season", "player_id", "league"])
        ratings_league = {(p, s): lg for p, s, lg in zip(r.player_id, r.season, r.league)}
    except Exception:
        pass
    ASSETS.mkdir(parents=True, exist_ok=True)
    sil = silhouette(kind)
    (assets(kind) / "silhouette.json").write_text(json.dumps(sil))
    print(f"{kind}: piece {sil['extent_x'][0]:.4f}..{sil['extent_x'][1]:.4f} m along x, {sil['height']:.4f} m tall")
    shared_maps(kind)
    jobs = []
    for pid, p in race["players"].items():
        if only and pid not in only:
            continue
        for _, team, season, lid in p["swaps"]:
            lk = p["looks"][lid]
            league = ratings_league.get((pid, season), "nfl")
            jobs.append((pid, lid, lk, str(p["number"] or ""), p["last"], p.get("card") or p["last"], season, league,
                         kind))
    jobs = list({(j[0], j[1]): j for j in jobs}.values())
    with Pool() as pool:
        for i, _ in enumerate(pool.imap_unordered(paint_look, jobs), 1):
            if i % 25 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"{len(jobs)} figure prints in {assets(kind)}")


SAMPLES = {"rb": [("Green Bay Packers", 1936, "14", "HINKLE"), ("Cleveland Browns", 1963, "32", "BROWN"),
                  ("Chicago Bears", 1977, "34", "PAYTON"), ("Detroit Lions", 1997, "20", "SANDERS"),
                  ("Dallas Cowboys", 1995, "22", "SMITH"), ("Baltimore Ravens", 2024, "22", "HENRY")],
           "wr": [("Green Bay Packers", 1942, "14", "HUTSON"), ("Baltimore Colts", 1959, "82", "BERRY"),
                  ("San Diego Chargers", 1965, "19", "ALWORTH"), ("San Francisco 49ers", 1989, "80", "RICE"),
                  ("Detroit Lions", 2012, "81", "JOHNSON"), ("Seattle Seahawks", 2026, "11", "SMITH-NJIGBA")]}


def sample(kind: str, out=None):
    """Six of them, front over back, on a board-green ground (and the receiver's ball pencilled in)."""
    from team_colors import look
    tiles = []
    for team, s, num, last in SAMPLES[kind]:
        lk = look(team, s)
        for back in (False, True):
            tiles.append(finish(paint_side(lk, num, last, s, "nfl", back, kind=kind), back, kind))
    sheet = Image.new("RGBA", (W * 6, H * 2), (78, 112, 70, 255))
    for i, t in enumerate(tiles):
        sheet.alpha_composite(t, ((i // 2) * W, (i % 2) * H))
    if kind == "wr":
        d = ImageDraw.Draw(sheet)
        rx, ry = BALL_LONG * BALL_R[kind] * PX_PER_M, BALL_R[kind] * PX_PER_M
        for i in range(6):
            cx, cy = i * W + BALL_AT[0], BALL_AT[1]
            pts = [(rx * np.cos(a), ry * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 40)]
            t = np.radians(BALL_TILT)
            d.polygon([(cx + x * np.cos(t) + y * np.sin(t), cy - x * np.sin(t) + y * np.cos(t)) for x, y in pts],
                      fill=(110, 62, 34, 255))
    sheet.convert("RGB").resize((W * 3, H)).save(out or assets(kind) / "sample_figures.png")
    print("samples written")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--position", choices=["rb", "wr"], default="rb")
    ap.add_argument("--sample", nargs="?", const="", default=None, help="paint a sample sheet (to this path)")
    ap.add_argument("--only", help="comma-separated player ids")
    a = ap.parse_args()
    if a.sample is not None:
        sample(a.position, a.sample or None)
    else:
        main(a.position, set(a.only.split(",")) if a.only else None)
