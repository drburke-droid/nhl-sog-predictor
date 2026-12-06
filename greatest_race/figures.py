"""
Paint the tin figures and their name cards.

The figures are drawn after the lithographed tin players of the old Canadian
table-hockey games: one die-cut plate for every figure (one mould, many paint
jobs), the player facing you in his crouch with his stick across him, painted
like an illustration (soft modelling, a face, folds in the sweater), set in a
white enamel margin that the die follows round him, and standing on a base
strip that carries the stick's blade, a pressed rib, and the rolled tab that
wraps the rod at the left.  Years of play have chipped the enamel off the base
strip's edges and the tab, down to the tin and to rust.

The front shows the chest (the number, or the band for a banded sweater), the
back the name and number.  The back is the mirror image of the plate, as on a
real figure.  One relief map (the die's emboss) and one wear map (paint gone
to bare tin) serve every figure.

    python greatest_race/figures.py      ->  out/assets/
        silhouette.json        the plate's outline (metres, origin at the rod on the ice)
        fig_<id>_<look>.png    front | back, 2 x 982 x 876
        fig_relief.png         the emboss, front | back (shared)
        fig_wear.png           where the paint is worn to bare tin, front | back (shared)
        card_<id>_<look>.png   name card, 1200 x 288
    python greatest_race/figures.py --sample   ->  out/assets/sample_figures.png
"""
import hashlib
import json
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

# The drawing is laid out in "reference" pixels (a 1200 x 1120 scan of an old figure);
# the print is that at REF base pixels per reference pixel, supersampled SS times.
REF = 0.85
OX, OY = 30, 20                         # the reference pixel at the print's top-left corner
W, H = round(1155 * REF), round(1030 * REF)
SS = 2
PLATE_TOP, PLATE_BOT = 38, 1030         # head (with its margin) and the base strip's bottom edge
FIG_H = 0.096                           # metres: the plate's height
M_PER_REF = FIG_H / (PLATE_BOT - PLATE_TOP)
PX_PER_M = REF / M_PER_REF              # print pixels per metre
LIFT = 0.001                            # the plate's bottom edge clears the ice by this much
PIVOT_REF = 205                         # the rod, inside the rolled tab
BLADE_REF = 960                         # the middle of the printed blade, where the puck sits (race.py BLADE)

INK = (34, 26, 22)
SKIN = (238, 186, 152)
WHITE = (241, 238, 229)                 # the plate's enamel
RUST, RUST_DARK, TIN = (128, 74, 38), (74, 44, 26), (168, 166, 158)
HAIR = ["#2b1d14", "#4a3020", "#6b4a2b", "#1c1a19", "#8a6a3a", "#3b2a1e"]
STICK = (232, 222, 192)
TAN_GLOVE = (206, 168, 62)
NUMBER_FIX = {"Max Bentley": 7, "Frank Mahovlich": 27, "Pavel Datsyuk": 13}
HELMET_FROM = 1974        # debut season from which a figure wears a helmet
HELMET_ANYWAY = {"Stan Mikita"}
TAN_GLOVES_BEFORE = 1967  # brown leather gloves before expansion, team colours after
CHEST_BAND = {"MTL"}      # sweaters with a band across the chest instead of a number on it
LIGHT = np.array([0.42, -0.52, 0.74])  # the printed modelling's light: upper right, in front
LIGHT = LIGHT / np.linalg.norm(LIGHT)

# ---------------------------------------------------------------- the pose
# reference pixels, as he faces you; his right side on your left
HEAD = [(336, 120), (346, 96), (372, 84), (405, 84), (432, 96), (444, 122), (443, 160), (434, 190),
        (414, 210), (388, 218), (362, 210), (345, 188), (337, 158)]
HAIR_CAP = [(331, 132), (329, 96), (344, 68), (372, 53), (405, 50), (432, 60), (447, 86), (448, 122),
            (439, 106), (420, 97), (395, 94), (370, 97), (350, 106), (340, 126)]
HELMET = [(325, 152), (323, 104), (337, 70), (367, 49), (405, 45), (437, 56), (453, 84), (456, 120),
          (455, 152), (442, 150), (440, 114), (420, 100), (390, 96), (360, 100), (342, 114), (341, 152)]
EAR_L = [(339, 136), (328, 133), (323, 152), (329, 172), (342, 177)]
EAR_R = [(441, 131), (452, 127), (457, 146), (450, 166), (440, 169)]
NECK = [(364, 186), (414, 186), (420, 240), (358, 240)]
TORSO = [(348, 202), (296, 210), (252, 224), (222, 246), (236, 300), (258, 336), (262, 390), (264, 440),
         (300, 452), (380, 458), (452, 456), (494, 446), (500, 380), (505, 322), (522, 262), (500, 236),
         (452, 216), (430, 204)]
SH_L, EL_L, WR_L = (252, 262), (152, 334), (217, 412)     # his right arm: the top hand
SH_R, EL_R, WR_R = (492, 282), (546, 410), (467, 549)     # his left arm: the bottom hand
GRIP_L, GRIP_R = (262, 466), (432, 610)                   # where the hands hold the stick
PANTS = [(266, 438), (300, 430), (380, 436), (460, 438), (506, 444), (546, 470), (572, 522), (580, 592),
         (574, 622), (520, 630), (470, 624), (440, 592), (402, 602), (382, 624), (320, 624), (270, 614),
         (260, 560), (260, 490)]
HIP_L, KNEE_L, ANK_L = (322, 596), (344, 702), (418, 822)
HIP_R, KNEE_R, ANK_R = (522, 606), (562, 716), (612, 864)
BOOT_L = [(386, 810), (430, 798), (460, 812), (470, 850), (468, 896), (452, 913), (410, 912), (388, 882),
          (380, 845)]
HOLDER_L = [(398, 904), (468, 899), (472, 916), (400, 923)]
BLADE_L = [(390, 921), (478, 908), (486, 918), (478, 934), (410, 948), (391, 940)]
BOOT_R = [(586, 858), (628, 850), (652, 878), (690, 903), (696, 934), (670, 948), (606, 946), (586, 916),
          (580, 886)]
HOLDER_R = [(600, 942), (690, 935), (692, 949), (602, 955)]
BLADE_R = [(594, 953), (702, 940), (708, 951), (700, 962), (604, 968)]
STICK_BUTT, STICK_HEEL = (240, 448), (822, 940)
STICK_BLADE = [(798, 914), (832, 934), (880, 940), (1000, 941), (1098, 936), (1106, 950), (1098, 968),
               (1000, 971), (850, 972), (814, 966), (794, 942)]
TAPE = [(846, 940), (1000, 942), (1097, 938), (1100, 966), (1000, 969), (850, 970)]
BASE_MAIN = (62, 836, 1152, 1030, 30)          # x0, y0, x1, y1, corner radius
BASE_TAB = (62, 726, 292, 1030, 28)
TUBE = (138, 268)                              # the rolled tab, x0, x1
TUBE_PARTS = [(732, 792), (832, 928), (944, 1026)]
WINDOW = (140, 794, 266, 830)
RECESS = (828, 882, 1102, 964)                 # the pressed panel the blade is printed in
RIB = (372, 966, 1100, 978)                    # the long pressed rib along the strip
PLATE_FILL = [[(330, 600), (575, 600), (628, 760), (700, 838), (470, 838), (440, 800), (400, 700)],
              [(238, 440), (300, 440), (322, 560), (264, 604), (250, 520)]]   # where the die is solid


def catmull(pts, closed=True, n=10):
    """Smooth closed (or open) curve through pts."""
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p[-1], p, p[0], p[1]])
    else:
        p = np.vstack([p[0], p, p[-1]])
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
    """A tapered limb with round ends, as one polygon."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    d = p1 - p0
    L = np.hypot(*d) + 1e-9
    u = d / L
    nrm = np.array([-u[1], u[0]])
    ang = np.arctan2(nrm[1], nrm[0])
    pts = []
    for a in np.linspace(ang, ang - np.pi, n):
        pts.append(p1 + r1 * np.array([np.cos(a), np.sin(a)]))
    for a in np.linspace(ang - np.pi, ang - 2 * np.pi, n):
        pts.append(p0 + r0 * np.array([np.cos(a), np.sin(a)]))
    return [tuple(q) for q in pts]


def along(p0, p1, t):
    return tuple(np.array(p0, float) + (np.array(p1, float) - np.array(p0, float)) * t)


def band_poly(p0, p1, r0, r1, t0, t1):
    """The stretch of a limb between fractions t0 and t1 of its length (wider than the limb; clipped)."""
    a, b = np.array(along(p0, p1, t0)), np.array(along(p0, p1, t1))
    ra, rb = r0 + (r1 - r0) * t0, r0 + (r1 - r0) * t1
    d = b - a
    nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9)
    return [tuple(a + nrm * ra * 1.6), tuple(b + nrm * rb * 1.6), tuple(b - nrm * rb * 1.6), tuple(a - nrm * ra * 1.6)]


def rrect(x0, y0, x1, y1, r, n=8):
    """A rounded rectangle as a polygon."""
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return pts


def darker(c, k):
    return tuple(int(v * k) for v in c)


# ------------------------------------------------------------------ canvas

class Canvas:
    """One side of the print, at SS times the base resolution.  Shapes are given in
    reference pixels as seen from the front; the back is drawn mirrored."""

    def __init__(self, mirror: bool, seed: int = 0):
        self.mirror = mirror
        self.h, self.w = H * SS, W * SS
        self.rgb = np.zeros((self.h, self.w, 3), np.float32)
        self.person = np.zeros((self.h, self.w), bool)       # the painted player (not the plate)
        self.base = np.zeros((self.h, self.w), bool)         # the base strip
        self.relief = np.zeros((self.h, self.w), np.float32)
        self.rng = np.random.default_rng(seed)
        self.k = REF * SS                                      # canvas pixels per reference pixel

    def P(self, x, y):
        X = (x - OX) * self.k
        return (self.w - X if self.mirror else X), (y - OY) * self.k

    def mask(self, *polys) -> np.ndarray:
        im = Image.new("L", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        for poly in polys:
            d.polygon([self.P(*p) for p in poly], fill=255)
        return np.asarray(im) > 127

    def stroke_layer(self, lines, width, blur):
        """Soft brush strokes (open polylines, reference pixels) as a 0..1 layer;
        returns (layer, its bounding box) - the layer is only filled inside the box."""
        im = Image.new("L", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        for pts in lines:
            q = [self.P(*p) for p in catmull(pts, closed=False, n=8)] if len(pts) > 1 else [self.P(*pts[0])] * 2
            d.line(q, fill=255, width=max(1, int(width * self.k)), joint="curve")
            if len(pts) == 1:
                x, y = q[0]
                r = width * self.k / 2
                d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        bb = im.getbbox()
        if bb is None:
            return np.zeros((self.h, self.w), np.float32), (0, 0, 1, 1)
        pad = int(3 * blur * self.k) + 4
        x0, y0 = max(0, bb[0] - pad), max(0, bb[1] - pad)
        x1, y1 = min(self.w, bb[2] + pad), min(self.h, bb[3] + pad)
        sub = np.asarray(im.crop((x0, y0, x1, y1))).astype(np.float32) / 255
        if blur:
            sub = cv2.GaussianBlur(sub, (0, 0), max(0.5, blur * self.k))
        out = np.zeros((self.h, self.w), np.float32)
        out[y0:y1, x0:x1] = sub
        return out, (y0, y1, x0, x1)

    def modelled(self, m, roundness=1.0, gloss=0.06, amb=0.45):
        """Soft modelling of one part, as the litho artist painted it: flat in the
        middle, turning away at the edges, lit from the upper right; a darker painted
        contour.  Returns the shading factor (h, w, 3) and the distance to the edge."""
        dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
        r = max(float(dist.max()), 1.0)
        turn = min(r, 26 * self.k) * roundness
        hgt = np.sqrt(np.clip(dist / turn, 0, 1)) * turn
        hgt = cv2.GaussianBlur(hgt, (0, 0), max(1.0, turn * 0.25))
        gy, gx = np.gradient(hgt)
        n = np.dstack([-gx, -gy, np.ones_like(hgt)])
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        lam = np.clip(n @ LIGHT, 0, 1) / LIGHT[2]
        half = LIGHT + np.array([0, 0, 1.0])
        half /= np.linalg.norm(half)
        spec = np.clip(n @ half, 0, 1) ** 24 * gloss
        f = amb + (1.0 - amb) * np.clip(lam, 0, 1.25)
        rim = np.exp(-dist / (2.0 * self.k))
        f = f * (1 - 0.28 * rim)
        return np.dstack([f, f, f]) + spec[..., None], dist, r

    def part(self, polys, color, bands=(), roundness=1.0, gloss=0.06, lift=0.6, clip=None, person=True, amb=0.45):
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
        for bpolys, bcol in bands:
            bm = self.mask(*bpolys)[y0:y1, x0:x1] & mm
            base[bm] = np.array(bcol, np.float32) / 255
        f, dist, r = self.modelled(mm, roundness, gloss, amb)
        sub = self.rgb[y0:y1, x0:x1]
        sub[mm] = np.clip(base[mm] * f[mm], 0, 1.1)
        if person:
            self.person[y0:y1, x0:x1] |= mm
        if lift:
            dome = np.sqrt(np.clip(dist / min(r, 30 * self.k), 0, 1)) * lift
            self.relief[y0:y1, x0:x1][mm] = dome[mm]
        return m

    def shade(self, layer, amount, color=(0, 0, 0), clip=None):
        """Lay a soft tone (folds, shadows: towards color; highlights: towards white).
        layer is a stroke_layer() result, or a full-size array."""
        if isinstance(layer, tuple):
            layer, (y0, y1, x0, x1) = layer
        else:
            y0, y1, x0, x1 = 0, self.h, 0, self.w
        a = layer[y0:y1, x0:x1] * amount
        if clip is not None:
            a = a * clip[y0:y1, x0:x1]
        sub = self.rgb[y0:y1, x0:x1]
        self.rgb[y0:y1, x0:x1] = sub * (1 - a[..., None]) + np.array(color, np.float32)[None, None] / 255 * a[..., None]

    def text(self, s, font_path, size, center, fill, stroke=None, stroke_w=0, clip=None, max_w=None, angle=0.0):
        """Text centred at a reference point, turned by angle (degrees, counter-clockwise),
        clipped to a mask (never mirrored)."""
        font = ImageFont.truetype(str(font_path), int(size * self.k))
        probe = ImageDraw.Draw(Image.new("L", (8, 8)))
        box = probe.textbbox((0, 0), s, font=font, stroke_width=int(stroke_w * self.k))
        tw, th = box[2] - box[0], box[3] - box[1]
        if max_w and tw > max_w * self.k:
            return self.text(s, font_path, size * max_w * self.k / tw, center, fill, stroke, stroke_w, clip, None, angle)
        layer = Image.new("RGBA", (tw + 8, th + 8), (0, 0, 0, 0))
        ImageDraw.Draw(layer).text((4 - box[0], 4 - box[1]), s, font=font, fill=fill,
                                   stroke_width=int(stroke_w * self.k), stroke_fill=stroke)
        if angle:
            layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
        cx, cy = self.P(*center)
        im = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        im.alpha_composite(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)))
        a = np.asarray(im).astype(np.float32) / 255
        if clip is not None:
            a[..., 3] *= clip
        # printed on the cloth: it takes the modelling of what is under it
        lum = np.clip(self.rgb.mean(axis=2, keepdims=True) / (self.rgb.mean() + 1e-6), 0.6, 1.15)
        self.rgb = self.rgb * (1 - a[..., 3:4]) + a[..., :3] * np.clip(lum, 0.7, 1.05) * a[..., 3:4]


# ------------------------------------------------------------ the base strip

def paint_base(c: Canvas):
    """The base strip: white enamel with a pressed rib, the pressed panel for the
    blade, and the rolled tab around the rod."""
    m = c.mask(rrect(*BASE_MAIN), rrect(*BASE_TAB))
    c.base |= m
    c.rgb[m] = np.array(WHITE, np.float32) / 255
    # a soft grey toward the edges, where the plate's edge is turned
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5)
    c.shade(np.exp(-dist / (9 * c.k)) * m, 0.22, (150, 156, 170))
    c.relief[m] = 0.15
    # the pressed panel and rib: a dark edge on the top/left, a light one on the bottom/right
    for (x0, y0, x1, y1), depth in ((RECESS, 0.10), (RIB, 0.08)):
        inner = c.mask(rrect(x0, y0, x1, y1, min(8, (y1 - y0) / 2 - 1)))
        c.relief[inner] = depth
        up = c.mask(rrect(x0, y0 - 3, x1, y0 + 4, 3))
        dn = c.mask(rrect(x0, y1 - 4, x1, y1 + 3, 3))
        c.shade(cv2.GaussianBlur(up.astype(np.float32), (0, 0), 1.2 * c.k), 0.55, (70, 70, 74))
        c.shade(cv2.GaussianBlur(dn.astype(np.float32), (0, 0), 1.2 * c.k), 0.6, (255, 255, 255))
    # the rolled tab: a tin tube, the window cut out of it
    x0, x1 = TUBE
    for y0, y1 in TUBE_PARTS:
        tm = c.mask(rrect(x0, y0, x1, y1, 8))
        xs = np.arange(c.w, dtype=np.float32)
        a, b = sorted((c.P(x0, 0)[0], c.P(x1, 0)[0]))
        u = np.clip((xs - a) / max(b - a, 1), 0, 1)
        u = 1 - u if c.mirror else u
        prof = 0.62 + 0.42 * np.clip(np.sin(np.pi * np.clip(u * 1.15 - 0.05, 0, 1)), 0, 1) ** 0.7 \
            - 0.25 * (u > 0.8) * (u - 0.8) * 5
        col = np.array(WHITE, np.float32) / 255 * prof[None, :, None]
        c.rgb[tm] = np.broadcast_to(col, c.rgb.shape)[tm]
        c.relief[tm] = (0.15 + 0.55 * np.sin(np.pi * u))[None, :].repeat(c.h, 0)[tm]
    win = c.mask(rrect(*WINDOW, 4))
    c.rgb[win] = np.array((22, 20, 20), np.float32) / 255
    c.relief[win] = 0.0


# ------------------------------------------------------------ the likeness

FIG_EYES = ((373.0, 149.0), (413.0, 149.0))     # where his eyes go (reference pixels): a real head's size on the figure
PHOTO_EXPOSURE = 0.655                          # a colour photo's face brightness is brought toward this
HELMETS = False                                 # the figures go bareheaded: their faces are the point
STICKS = {"wood": (STICK, STICK), "alloy": ((198, 200, 205), STICK), "composite": ((40, 40, 44), (40, 40, 44))}
ALLOY_FROM, COMPOSITE_FROM = 1993, 2003         # the stick he carries, by the look's seasons
SKIN_RAMP = [(0.0, (58, 28, 24)), (0.22, (116, 56, 44)), (0.45, (186, 112, 86)), (0.64, SKIN),
             (0.84, (250, 212, 186)), (1.0, (255, 238, 222))]


@lru_cache(maxsize=1)
def faces() -> dict:
    p = ROOT / "faces.json"
    return json.loads(p.read_text()) if p.exists() else {}


def ramp(t, stops):
    """Colour (0..1 floats) along a ramp of (position, sRGB) stops."""
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32) / 255
    t = np.clip(t, 0, 1)
    return np.dstack([np.interp(t, xs, cs[:, i]) for i in range(3)])


def hair_stops(h):
    h = np.asarray(h, np.float32)
    sheen = np.array([255, 236, 205], np.float32)          # a warm sheen, not grey
    lit = lambda a: tuple(h + (sheen - h) * a * (0.5 + 0.5 * h.mean() / 255))
    return [(0.0, tuple(h * 0.22)), (0.3, tuple(h * 0.6)), (0.55, tuple(h)), (0.8, lit(0.12)), (1.0, lit(0.3))]


def skin_stops(skin):
    """The skin ramp, moved to a darker or lighter complexion (faces.json "skin")."""
    if skin is None:
        return SKIN_RAMP
    k = np.asarray(hex_rgb(skin), np.float32) / np.asarray(SKIN, np.float32)
    return [(t, tuple(np.clip(np.asarray(col, np.float32) * k, 0, 255))) for t, col in SKIN_RAMP]


def likeness(pid: str):
    """Everything the painting needs from his photo, or None (no usable photo)."""
    import likeness as lk
    f = faces().get(pid)
    if not f or f.get("photo") is False or not (lk.PHOTOS / f"{pid}.png").exists():
        return None
    eyes = f["eyes"]
    rgba = lk.load_photo(pid)
    fg = lk.head_mask(pid, eyes)
    notskin, hair, colour = lk.skin_and_hair(pid, eyes, rgba[..., :3], fg)
    if f.get("hair"):
        hair = np.asarray(hex_rgb(f["hair"]), np.float32)
    elif not colour:
        # black and white: his hair's tone, as a brown of that lightness
        v = float(hair.mean()) / 255
        hair = np.asarray(ramp(np.array([[v]]), [(0.0, (22, 18, 16)), (0.25, (40, 28, 20)), (0.45, (74, 50, 32)),
                                                  (0.65, (122, 90, 56)), (0.85, (176, 140, 92)),
                                                  (1.0, (200, 170, 120))])[0, 0] * 255)
    # the photo's ground, beside and above his head: to tell his hair from it
    fx, fy = lk.face_coords(rgba.shape, eyes)
    px = rgba[..., :3][(fy < -2.5) | ((np.abs(fx) > 1.9) & (fy < -0.3))].astype(np.float32) / 255
    med = np.median(px, axis=0) if len(px) > 100 else np.zeros(3, np.float32)
    bg = (med, np.maximum(np.median(np.abs(px - med), axis=0) * 1.5, 0.035) if len(px) > 100 else np.ones(3))
    return {"rgb": rgba[..., :3], "fg": fg, "notskin": notskin, "prior": bool(f.get("prior")),
            "trim": bool(f.get("trim")), "hair": tuple(float(v) for v in hair), "eyes": eyes, "colour": colour,
            "skin": f.get("skin"), "chin": float(f.get("chin", 1.75)), "cutout": bool(rgba[..., 3].min() < 128), "bg": bg}


def photo_head(c: "Canvas", L: dict, clip_to: np.ndarray):
    """Paint his head from his photo: the photo laid so that his eyes are where the
    figure's are and cut out round his head and hair.  A colour photo keeps its own
    colours, brought to one exposure; a black and white one is tinted like a
    hand-coloured print, its light and shade in a skin colour and a hair colour.
    The figure's modelling goes over it, lightly, so it sits in the figure's light."""
    import likeness as lk
    k = c.k
    bx0, by0 = c.P(292, 14)
    bx1, by1 = c.P(488, 244)
    bx0, bx1 = sorted((max(0, int(bx0)), min(c.w, int(bx1))))
    by0, by1 = max(0, int(by0)), min(c.h, int(by1))
    w, h = bx1 - bx0, by1 - by0
    # the similarity from the photo to this box
    src = np.array(L["eyes"], np.float32)
    dst = np.array([c.P(*FIG_EYES[0]), c.P(*FIG_EYES[1])], np.float32) - [bx0, by0]
    v, u = src[1] - src[0], dst[1] - dst[0]
    s_ = np.hypot(*u) / np.hypot(*v)
    a = np.arctan2(u[1], u[0]) - np.arctan2(v[1], v[0])
    M = np.array([[s_ * np.cos(a), -s_ * np.sin(a), 0], [s_ * np.sin(a), s_ * np.cos(a), 0]], np.float32)
    M[:, 2] = dst[0] - M[:, :2] @ src[0]
    warp = lambda img, bm=cv2.BORDER_REPLICATE: cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=bm)
    rgb = np.clip(warp(L["rgb"].astype(np.float32) / 255), 0, 1)
    fg = np.clip(warp(L["fg"]), 0, 1)              # (a head the photo cuts off goes on past its edge)
    notskin = np.clip(warp(L["notskin"]), 0, 1)
    fx, fy = lk.face_coords((h, w), [tuple(dst[0]), tuple(dst[1])])
    fyc = np.where(fy > 0, fy * 1.75 / L["chin"], fy)              # (a head bowed: his chin nearer his eyes)

    # what of the photo becomes his head: his head and hair down to the jaw (his own
    # neck is the figure's); never past the die's margin
    lum = rgb @ np.array([0.30, 0.59, 0.11], np.float32)
    reach = lk.ellipse(fx, fy, 0, -0.38, 1.4, 2.02)                 # a skull's reach, hair and ears included
    jaw = lk.ellipse(fx, fyc, 0, 0.25, 1.06, 1.5)                    # chin at 1.75, cheeks at 1.06
    inner = lk.ellipse(fx, fyc, 0, 0.5, 0.8, 1.12)                   # the face itself: always all of it
    cap = np.zeros_like(fy, dtype=bool)
    if L["prior"]:                                                  # GrabCut took the background too: a plain head,
        fg = (lk.ellipse(fx, fy, 0, -0.42, 1.2, 1.88) | jaw).astype(np.float32)   # its hair painted as a cap
        cap = lk.ellipse(fx, fy, 0, -0.42, 1.2, 1.88) & ~lk.ellipse(fx, fy, 0, 0.12, 0.98, 1.45) & (fy < 0.3)

    paint = cap.astype(np.float32)                                  # where his hair is painted, not the photo's
    hair = L["hair"]
    if not L["prior"] and not L["cutout"]:
        # hair GrabCut lost to a ground of its own darkness: a head's worth at least, the
        # photo's where it is not the ground, his hair's colour painted where it is
        skull = lk.ellipse(fx, fy, 0, -0.4, 1.1, 1.7)
        fill = skull & (fg <= 0.5) & ~lk.ellipse(fx, fy, 0, 0.12, 0.98, 1.45) & (fy < 0.3)
        if fill.sum() > 20:
            med, sc = L["bg"]
            d = np.sqrt((((rgb - med) / sc) ** 2).mean(axis=2))
            d_hair = np.linalg.norm(rgb - np.asarray(hair, np.float32) / 255, axis=2)
            ground = np.clip((2.5 - d) / 1.5, 0, 1)                # like the ground,
            ground = np.maximum(ground, np.clip((d_hair - np.linalg.norm(rgb - med, axis=2)) / 0.1 + 0.5, 0, 1))
                                                                    # or more like it than like his hair
            real = fill & (ground < 0.2)
            if L["colour"] and real.sum() > 40:
                hair = tuple(np.median(rgb[real], axis=0) * 255)
            paint = np.maximum(paint, fill * ground)
            fg = np.maximum(fg, skull.astype(np.float32))
    mouth = lk.ellipse(fx, fyc, 0, 1.12, 0.5, 0.28)
    face_in = inner & ((fyc < 0.75) | mouth | (notskin < 0.9) | (not L["colour"]))   # not a collar against his jaw
    keep = face_in | ((fg > 0.5) & reach & ((fy < 0.25) | (jaw & (notskin < (0.5 if L["colour"] else 0.8)))))
    keep &= (fyc < 0.9) | lk.ellipse(fx, fyc, 0, 0.4, 0.98, 1.36) | inner      # under the mouth, only his chin
    if L["trim"]:                                                   # a collar up against his jaw
        keep &= ~((fyc > 0.7) & ~lk.ellipse(fx, fyc, 0, 0.4, 0.72, 1.22))
    # a clean outline, without islands
    keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 2.0 * k) > 0.5
    n_, lab_ = cv2.connectedComponents(keep.astype(np.uint8))
    cx_, cy_ = [int(v) for v in dst.mean(axis=0)]
    if n_ > 2 and lab_[cy_, cx_] > 0:
        keep = lab_ == lab_[cy_, cx_]
    n_, lab_ = cv2.connectedComponents((~keep).astype(np.uint8))        # and without holes
    edge = set(lab_[0]) | set(lab_[-1]) | set(lab_[:, 0]) | set(lab_[:, -1])
    keep |= ~np.isin(lab_, list(edge)) & ~keep
    chin_zone = lk.ellipse(fx, fyc, 0, 1.2, 0.9, 0.5) & ~mouth & (fg > 0.5)
    bearded = L["colour"] and chin_zone.sum() > 30 and float((notskin[chin_zone] > 0.7).mean()) > 0.5
    if bearded:                                                     # a beard: below the jaw too
        keep |= (fg > 0.5) & reach & (notskin > 0.7) & (fy < 1.95) & lk.ellipse(fx, fy, 0, 0.25, 1.3, 1.75)
    keep = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.1 * k)
    keep = np.clip((keep - 0.5) * 2.5 + 0.5, 0, 1) * clip_to[by0:by1, bx0:bx1]
    m = keep > 0.5

    face_m = lk.ellipse(fx, fy, 0, 0.35, 0.95, 1.25) & m
    ls = float(np.median(lum[face_m & (lum > np.percentile(lum[face_m], 25))])) if face_m.sum() > 50 \
        else float(np.median(lum[m]))
    if L["colour"]:
        # his own colours, brought part way to one exposure (the roster's middle)
        g = float(np.clip((PHOTO_EXPOSURE / max(ls, 0.05)) ** 0.75, 0.85, 1.3))
        col = rgb * g
        col = np.where(col > 0.88, 0.88 + 0.12 * np.tanh((col - 0.88) / 0.12), col)
        col = cv2.bilateralFilter(col.astype(np.float32), 0, 0.05, 0.9 * k)
        if paint.max() > 0:                                         # the painted hair
            base = float(lum[paint > 0.5].mean()) if (paint > 0.5).any() else 0.3
            th = np.clip(0.5 + (lum - base) * 0.6, 0, 1)
            hp = cv2.GaussianBlur(paint, (0, 0), 1.0 * k)[..., None]
            col = col * (1 - hp) + ramp(th, hair_stops(hair)) * hp
        model = 0.25
    else:
        # a hand-tinted print: his skin at the skin colour's middle, his shadows at its deepest
        ld = float(np.percentile(lum[face_m], 4)) if face_m.sum() > 50 else 0.05
        t = 0.64 + (lum - ls) * min((0.64 - 0.12) / max(ls - ld, 0.05), 1.8)
        t = np.where(t > 0.64, 0.64 + 0.2 * np.tanh((t - 0.64) / 0.2), t)       # no blown highlights
        t = np.where(t < 0.12, 0.12 - 0.1 * np.tanh((0.12 - t) / 0.1), t)
        t = cv2.bilateralFilter(t.astype(np.float32), 0, 0.05, 0.9 * k)
        # hair where it is not skin, above the brows and at the sides; never round the eyes
        zone = np.clip(np.maximum((-0.95 - fy) / 0.25, (np.abs(fx) - 0.98) / 0.15), 0, 1)
        eyes_band = lk.ellipse(fx, fy, 0, -0.05, 1.0, 0.42)
        hp = np.clip(notskin * 1.3 - 0.15, 0, 1) * zone * (~eyes_band)
        hp = cv2.morphologyEx(hp.astype(np.float32), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(7 * k) | 1,) * 2))   # no specks
        hp *= np.clip((0.62 - t) / 0.2, 0, 1) if hair[0] < 90 else 1.0     # dark hair is dark
        hp = np.maximum(hp, paint)
        hp = cv2.GaussianBlur(hp.astype(np.float32), (0, 0), 1.0 * k)
        hl = np.clip(lum[hp > 0.5].mean() if (hp > 0.5).sum() > 30 else 0.3, 0.05, 0.95)
        th = np.clip(0.55 + (lum - hl) * 1.5, 0, 1)
        th = th + (0.5 + 0.25 * (th - 0.5) - th) * paint
        col = ramp(t, skin_stops(L["skin"])) * (1 - hp[..., None]) + ramp(th, hair_stops(hair)) * hp[..., None]
        # the lips and cheeks a little rosy, as the tinters did
        lips = lk.ellipse(fx, fy, 0, 1.12, 0.42, 0.16).astype(np.float32) * np.clip((0.62 - t) / 0.25, 0, 1)
        lips = cv2.GaussianBlur(lips, (0, 0), 0.8 * k)[..., None] * 0.3
        col = col * (1 - lips) + np.array([0.62, 0.27, 0.24], np.float32) * lips
        rosy = (lk.ellipse(fx, fy, -0.5, 0.7, 0.3, 0.25) | lk.ellipse(fx, fy, 0.5, 0.7, 0.3, 0.25)).astype(np.float32)
        rosy = cv2.GaussianBlur(rosy, (0, 0), 4 * k)[..., None] * 0.12 * (1 - hp[..., None])
        col = col * (1 - rosy) + np.array([0.85, 0.42, 0.38], np.float32) * rosy
        model = 0.35

    # the figure's modelling over it, lightly
    f, dist, r = c.modelled(m, roundness=1.0, gloss=0.03, amb=0.5)
    f = 1 + model * (f - 1)
    col = np.clip(col * f, 0, 1.05)
    sub = c.rgb[by0:by1, bx0:bx1]
    c.rgb[by0:by1, bx0:bx1] = sub * (1 - keep[..., None]) + col * keep[..., None]
    c.person[by0:by1, bx0:bx1] |= m
    dome = np.sqrt(np.clip(dist / min(r, 30 * k), 0, 1)) * 0.9
    c.relief[by0:by1, bx0:bx1][m] = dome[m]
    head_full = np.zeros((c.h, c.w), bool)
    head_full[by0:by1, bx0:bx1] = m
    return head_full


def photo_skin(L: dict) -> tuple:
    """His neck's colour: his cheeks' as photo_head prints them."""
    import likeness as lk
    if not L["colour"]:
        return hex_rgb(L["skin"]) if L["skin"] else SKIN
    rgb = L["rgb"].astype(np.float32) / 255
    lum = rgb @ np.array([0.30, 0.59, 0.11], np.float32)
    fx, fy = lk.face_coords(rgb.shape, L["eyes"])
    fm = lk.ellipse(fx, fy, 0, 0.35, 0.95, 1.25) & (L["fg"] > 0.5)
    ls = float(np.median(lum[fm & (lum > np.percentile(lum[fm], 25))])) if fm.sum() > 50 else 0.6
    g = float(np.clip((PHOTO_EXPOSURE / max(ls, 0.05)) ** 0.75, 0.85, 1.3))
    cheeks = lk.ellipse(fx, fy, -0.42, 0.55, 0.16, 0.16) | lk.ellipse(fx, fy, 0.42, 0.55, 0.16, 0.16)
    cm = np.clip(np.median(rgb[cheeks], axis=0) * g * 0.92, 0, 1)       # under the jaw, a little darker
    return tuple(int(v * 255) for v in cm)


# -------------------------------------------------------------------- paint

def paint_side(lk: dict, number: str, last: str, helmet: bool, hair: str, back: bool, seed: int = 0,
               team: str = "", vintage: bool = False, kit: dict | None = None) -> Canvas:
    """One side of a figure.  kit: what is his own (his likeness, his build, his
    stick); without it the figure is the generic one."""
    kit = kit or {}
    c = Canvas(mirror=back, seed=seed)
    jersey, stripe, trim, pants = (hex_rgb(lk[k]) for k in ("jersey", "stripe", "trim", "pants"))
    glove = TAN_GLOVE if vintage else pants
    cuff = darker(TAN_GLOVE, 0.8) if vintage else stripe
    hair_rgb = hex_rgb(hair)
    band = team in CHEST_BAND
    b = kit.get("build", 1.0)                       # his build: the body widened or narrowed about its middle
    sx = lambda pts, cx: [(cx + (x - cx) * b, y) for x, y in pts]
    sh_l, el_l = (SH_L[0] - (b - 1) * 110, SH_L[1]), (EL_L[0] - (b - 1) * 50, EL_L[1])
    sh_r, el_r = (SH_R[0] + (b - 1) * 110, SH_R[1]), (EL_R[0] + (b - 1) * 50, EL_R[1])
    shaft, blade_rgb = STICKS[kit.get("stick", "wood")]
    neck_rgb = photo_skin(kit["likeness"]) if kit.get("likeness") is not None else SKIN
    paint_base(c)

    def stripes(p0, p1, r0, r1, t0, t1):
        """A trim | stripe | trim band round a limb between t0 and t1."""
        w = (t1 - t0)
        return [([band_poly(p0, p1, r0, r1, t0, t1)], trim),
                ([band_poly(p0, p1, r0, r1, t0 + w * 0.18, t1 - w * 0.18)], stripe)]

    def leg(hip, knee, ankle, t0, t1, boot, holder, blade):
        c.part([capsule(knee, ankle, 46 * b, 33 * b)], jersey, bands=stripes(knee, ankle, 46 * b, 33 * b, t0, t1),
               lift=0.55)
        c.part([capsule(hip, knee, 56 * b, 46 * b)], jersey, lift=0.6)
        c.part([catmull(blade, n=4)], (214, 218, 224), roundness=0.4, gloss=0.3, lift=0.25)
        c.part([holder], (226, 226, 222), roundness=0.5, lift=0.3)
        bm = c.part([catmull(boot, n=5)], (30, 28, 30), gloss=0.15, lift=0.5)
        # laces and the tongue
        xs = [p[0] for p in boot]
        ys = [p[1] for p in boot]
        cx, top = (min(xs) + max(xs)) / 2, min(ys)
        c.shade(c.stroke_layer([[(cx - 14, top + 18 + 12 * i), (cx + 16, top + 14 + 12 * i)] for i in range(4)],
                               2.2, 0.4), 0.55, (150, 140, 128), clip=bm)

    def arm(sh, el, wr, t0, t1, on_upper):
        segs = [capsule(sh, el, 42 * b, 36 * b), capsule(el, wr, 36 * b, 31 * b)]
        bands = stripes(sh, el, 42 * b, 36 * b, t0, t1) if on_upper else stripes(el, wr, 36 * b, 31 * b, t0, t1)
        m = c.part(segs, jersey, bands=bands, lift=0.6)
        # creases at the elbow
        ex, ey = el
        c.shade(c.stroke_layer([[(ex - 18, ey - 10), (ex, ey + 2), (ex + 20, ey - 4)],
                                [(ex - 10, ey + 14), (ex + 8, ey + 20)]], 4, 3), 0.35, clip=m)
        return m

    def glove_part(grip, elbow):
        """A gauntlet glove: the flared cuff up the forearm, the hand closed round the
        stick (the fingers as bands across it), the knuckle rolls on its back."""
        g = np.array(grip, float)
        fd = g - np.array(elbow, float)
        fd /= np.linalg.norm(fd)
        fn = np.array([-fd[1], fd[0]])
        u = np.subtract(STICK_HEEL, STICK_BUTT).astype(float)
        u /= np.linalg.norm(u)
        n = np.array([-u[1], u[0]])
        a, b = g - fd * 26, g - fd * 104
        cuff = [tuple(a + fn * 27), tuple(b + fn * 40), tuple(b - fn * 40), tuple(a - fn * 27)]
        cm = c.part([catmull(cuff, n=4)], darker(glove, 0.94), lift=0.7, amb=0.42)
        c.shade(c.stroke_layer([[tuple(b + fn * 38 + fd * 8), tuple(b - fn * 38 + fd * 8)]], 7, 1.5), 0.4,
                (255, 246, 214), clip=cm)                                                    # the cuff's roll
        c.shade(c.stroke_layer([[tuple(a + fn * 24 - fd * 14), tuple((a + b) / 2 + fn * 30)]], 4, 2), 0.4,
                darker(glove, 0.45), clip=cm)
        q = lambda du, dn: tuple(g + u * du + n * dn)
        hand = catmull([q(-36, -26), q(-6, -34), q(30, -30), q(40, -6), q(36, 26), q(6, 34), q(-30, 30), q(-42, 4)], n=5)
        hm = c.part([hand], glove, lift=0.85, amb=0.42)
        c.shade(c.stroke_layer([[q(-24 + 18 * i, -30), q(-26 + 18 * i, -6), q(-22 + 18 * i, 28)] for i in range(4)],
                               3.2, 1.0), 0.5, darker(glove, 0.4), clip=hm)                    # between the fingers
        c.shade(c.stroke_layer([[q(-30, -18), q(0, -24), q(30, -18)], [q(-30, 0), q(0, -6), q(32, 0)]], 3, 1.5), 0.3,
                darker(glove, 0.5), clip=hm)                                                  # the rolls
        c.shade(c.stroke_layer([[q(-26, -26), q(10, -30)]], 6, 3), 0.35, (255, 248, 222), clip=hm)
        c.shade(c.stroke_layer([[q(-34, 22), q(30, 26)]], 8, 5), 0.35, darker(glove, 0.4), clip=hm)

    def stick():
        s = c.part([capsule(STICK_BUTT, STICK_HEEL, 12, 11.5, n=6)], shaft, roundness=0.5,
                   gloss=0.25 if shaft != STICK else 0.1, lift=0.35)
        tape = c.mask(band_poly(STICK_BUTT, STICK_HEEL, 12, 12, 0.73, 0.775)) & s
        c.rgb[tape] *= np.array(trim, np.float32) / 255
        for t0, t1, col in ((0.735, 0.748, stripe), (0.757, 0.77, jersey)):
            tm = c.mask(band_poly(STICK_BUTT, STICK_HEEL, 12, 12, t0, t1)) & s
            c.rgb[tm] = np.array(col, np.float32) / 255 * 0.92
        c.shade(c.stroke_layer([[along(STICK_BUTT, STICK_HEEL, 0.05), along(STICK_BUTT, STICK_HEEL, 0.95)]], 2.5, 1),
                0.5, (255, 255, 248), clip=s)
        if shaft == STICKS["composite"][0]:        # the maker's graphics down a composite shaft
            c.shade(c.stroke_layer([[along(STICK_BUTT, STICK_HEEL, 0.3), along(STICK_BUTT, STICK_HEEL, 0.62)]], 5, 0.8),
                    0.8, stripe, clip=s)
        c.part([catmull(STICK_BLADE, n=5)], blade_rgb, roundness=0.4, gloss=0.1, lift=0.3, person=False)
        t = c.part([TAPE], (30, 30, 34), roundness=0.4, gloss=0.15, lift=0.32, person=False)
        c.shade(c.stroke_layer([[(870 + 22 * i, 944), (866 + 22 * i, 968)] for i in range(10)], 2, 0.8), 0.35,
                (120, 120, 126), clip=t)

    def torso():
        hem = [([[(200, 404), (570, 404), (570, 442), (200, 442)]], trim),
               ([[(200, 412), (570, 412), (570, 434), (200, 434)]], stripe)]
        if band:
            hem = [([[(190, 298), (570, 320), (570, 394), (190, 378)]], trim),
                   ([[(190, 308), (570, 330), (570, 384), (190, 368)]], stripe)]
        t = c.part([catmull(sx(TORSO, 380), n=8)], jersey, bands=hem, lift=1.0, roundness=0.8)
        # folds: across the belly, under the arms
        c.shade(c.stroke_layer([[(280, 392), (340, 404), (400, 402)], [(300, 430), (380, 440), (470, 432)],
                                [(470, 300), (488, 360), (484, 420)], [(270, 250), (286, 300)]], 5, 5), 0.3, clip=t)
        c.shade(c.stroke_layer([[(420, 236), (470, 270), (488, 320)]], 10, 8), 0.18, (255, 255, 255), clip=t)
        return t

    def neckline(t):
        if not back:
            c.part([NECK], neck_rgb, lift=0.4, roundness=0.6, clip=~t)
            v = [(348, 202), (430, 204), (389, 270)]
            c.part([v], neck_rgb, lift=0.4, roundness=0.4, clip=t)
            c.shade(c.stroke_layer([[(388, 214), (389, 262)]], 6, 6), 0.25, (120, 60, 50), clip=c.mask(v))
            c.shade(c.stroke_layer([[(346, 202), (389, 272), (432, 204)]], 9, 0.6), 1.0, trim, clip=t)
            if vintage:          # the lace-up collar
                c.shade(c.stroke_layer([[(384, 268), (378, 300)], [(392, 268), (400, 298)], [(378, 282), (400, 282)]],
                                       3.5, 0.5), 1.0, trim, clip=t)
        else:
            c.part([NECK], neck_rgb, lift=0.4, roundness=0.6)
            c.shade(c.stroke_layer([[(350, 206), (389, 214), (430, 206)]], 10, 0.6), 1.0, trim, clip=t)

    def pants_part():
        p = c.part([catmull(sx(PANTS, 420), n=8)], pants, lift=0.8, roundness=0.8,
                   bands=[([[(220, 600), (620, 606), (620, 632), (220, 628)]], trim)])
        c.shade(c.stroke_layer([[(400, 470), (414, 540), (406, 600)], [(300, 470), (310, 540)],
                                [(500, 470), (530, 560)]], 5, 5), 0.35, clip=p)
        return p

    def tuck(t):
        """Gretzky's: the sweater tucked into his pants on his right side, so his stick
        would not catch it."""
        if not kit.get("tuck"):
            return
        poly = sx([(250, 452), (256, 420), (290, 409), (330, 414), (352, 432), (356, 452)], 380)
        p = c.part([catmull(poly, n=6)], pants, lift=0.8, roundness=0.7, clip=t)
        c.shade(c.stroke_layer([sx([(258, 422), (292, 410), (334, 416), (354, 434)], 380)], 6, 3), 0.45, clip=t)
        c.shade(c.stroke_layer([sx([(300, 396), (318, 414)], 380), sx([(330, 398), (338, 416)], 380)], 4, 3), 0.35,
                clip=t & ~p)                                                          # the sweater bunched above

    def head():
        L = kit.get("likeness")
        if L is not None and not back:
            die = cv2.erode(plate_mask(False).astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(16 * c.k) | 1,) * 2))
            photo_head(c, L, die.astype(np.float32))
            return
        h = c.part([catmull(HEAD, n=6)], SKIN, lift=0.9, roundness=1.0, gloss=0.03, amb=0.5)
        if not back:
            for ear in (EAR_L, EAR_R):
                e = c.part([catmull(ear, closed=False, n=5)], SKIN, lift=0.5, amb=0.6)
                c.shade(cv2.GaussianBlur(e.astype(np.float32), (0, 0), 3 * c.k) * e, 0.25, (160, 90, 70))
            face(h)
            if helmet:
                c.part([catmull(HELMET, n=6)], pants, gloss=0.3, lift=1.0, roundness=0.9)
                c.shade(c.stroke_layer([[(350, 80), (390, 62), (430, 70)]], 7, 4), 0.5, (255, 255, 255),
                        clip=c.mask(catmull(HELMET, n=6)))
                c.shade(c.stroke_layer([[(343, 152), (352, 196), (388, 218)], [(452, 150), (440, 194), (400, 218)]],
                                       3, 0.6), 0.9, (30, 30, 30), clip=h)
            else:
                hr = c.part([catmull(HAIR_CAP, n=6)], hair_rgb, lift=0.95, gloss=0.08, amb=0.55)
                rng = np.random.default_rng(3)
                strands = [[(x, 112 + rng.uniform(-6, 4)), (x + rng.uniform(4, 14), 80), (x + rng.uniform(10, 26), 58)]
                           for x in np.linspace(334, 440, 16)]
                c.shade(c.stroke_layer(strands, 2.2, 0.6), 0.4, darker(hair_rgb, 0.5), clip=hr)
                c.shade(c.stroke_layer(strands[3::3], 2.0, 0.6), 0.3, (255, 236, 205), clip=hr)
                c.shade(c.stroke_layer([[(352, 104), (372, 99), (396, 98), (420, 101), (440, 108)]], 7, 3), 0.35,
                        darker(hair_rgb, 0.6), clip=hr)
        else:
            if helmet:
                c.part([catmull(HELMET, n=6), catmull(HEAD, n=6)], pants, gloss=0.3, lift=1.0, roundness=0.9)
                c.shade(c.stroke_layer([[(350, 80), (390, 62), (430, 70)]], 7, 4), 0.5, (255, 255, 255),
                        clip=c.mask(catmull(HELMET, n=6)))
                for ear in (EAR_L, EAR_R):
                    c.part([catmull(ear, closed=False, n=5)], SKIN, lift=0.5, amb=0.6)
            else:
                for ear in (EAR_L, EAR_R):
                    c.part([catmull(ear, closed=False, n=5)], SKIN, lift=0.5, amb=0.6)
                back_hair = [(331, 132), (329, 96), (344, 68), (372, 53), (405, 50), (432, 60), (447, 86),
                             (448, 140), (440, 178), (420, 200), (388, 206), (356, 198), (338, 176)]
                hr = c.part([catmull(back_hair, n=6)], hair_rgb, lift=0.95, gloss=0.08, amb=0.55)
                c.shade(c.stroke_layer([[(350 + 16 * i, 70 + 4 * i), (356 + 14 * i, 190 - 6 * i)] for i in range(6)],
                                       2.5, 0.8), 0.25, (255, 235, 200), clip=hr)

    def face(h):
        """Painted as on the old figures: the light from the upper right, so the
        shadows fall to his right (your left) of the brow, nose, cheekbone and jaw."""
        shadow, deep = (150, 78, 58), (96, 46, 36)
        c.shade(c.stroke_layer([[(346, 112), (342, 150), (350, 182), (370, 206), (392, 216)]], 26, 12), 0.38, shadow,
                clip=h)
        c.shade(c.stroke_layer([[(428, 112), (438, 140)]], 10, 6), 0.18, (255, 236, 220), clip=h)
        c.shade(c.stroke_layer([[(350, 136), (372, 131), (390, 138)], [(398, 137), (414, 131), (432, 137)]], 13, 5),
                0.42, shadow, clip=h)                                                     # the sockets
        c.shade(c.stroke_layer([[(352, 127), (368, 121), (386, 126)], [(400, 125), (416, 120), (434, 125)]], 5.5, 1.0),
                0.9, darker(hair_rgb, 0.9), clip=h)                                       # brows
        for ex in (370, 416):
            eye = c.mask(catmull([(ex - 10, 141), (ex - 3, 136), (ex + 5, 136), (ex + 10, 140), (ex + 3, 144),
                                  (ex - 4, 144)], n=4)) & h
            c.rgb[eye] = np.array((226, 214, 204), np.float32) / 255
            iris = c.mask(catmull([(ex - 4, 136), (ex + 4, 136), (ex + 4, 144), (ex - 4, 144)], n=3)) & eye
            c.rgb[iris] = np.array((58, 40, 32), np.float32) / 255
            c.shade(c.stroke_layer([[(ex - 11, 141), (ex - 3, 135), (ex + 6, 135), (ex + 11, 140)]], 2.6, 0.5), 0.95,
                    (40, 24, 20), clip=h)                                                   # the lid's line
            c.shade(c.stroke_layer([[(ex + 1, 138)]], 1.6, 0.2), 0.7, (250, 245, 240), clip=h)
        c.shade(c.stroke_layer([[(394, 136), (388, 156), (384, 172)]], 7, 3.0), 0.5, shadow, clip=h)    # nose
        c.shade(c.stroke_layer([[(380, 176), (393, 181), (406, 177)]], 6, 2.0), 0.55, deep, clip=h)
        c.shade(c.stroke_layer([[(401, 140), (404, 164)]], 4, 2.0), 0.4, (255, 236, 222), clip=h)
        c.shade(c.stroke_layer([[(366, 160), (374, 176)], [(420, 158), (426, 172)]], 7, 5), 0.25, shadow, clip=h)
        c.shade(c.stroke_layer([[(377, 192), (392, 195), (409, 191)]], 4.0, 0.8), 0.85, (128, 52, 46), clip=h)  # mouth
        c.shade(c.stroke_layer([[(384, 200), (402, 200)]], 4, 1.5), 0.25, (255, 226, 212), clip=h)
        c.shade(c.stroke_layer([[(384, 206), (400, 206)]], 5, 2.0), 0.3, shadow, clip=h)
        c.shade(c.stroke_layer([[(362, 168)], [(426, 166)]], 12, 8), 0.16, (220, 90, 76), clip=h)

    # back to front
    if not back:
        leg(HIP_L, KNEE_L, ANK_L, 0.06, 0.42, BOOT_L, HOLDER_L, BLADE_L)
        leg(HIP_R, KNEE_R, ANK_R, 0.30, 0.64, BOOT_R, HOLDER_R, BLADE_R)
        pants_part()
        arm(sh_l, el_l, WR_L, 0.28, 0.68, True)
        arm(sh_r, el_r, WR_R, 0.62, 0.98, True)
        t = torso()
        tuck(t)
        if not band:
            c.text(number, FONTS / "Graduate-Regular.ttf", 74, (382, 336), fill=stripe + (255,),
                   stroke=trim + (255,), stroke_w=4, clip=t, max_w=120)
        neckline(t)
        head()
        stick()
        glove_part(GRIP_L, EL_L)
        glove_part(GRIP_R, EL_R)
    else:
        stick()
        glove_part(GRIP_L, EL_L)
        glove_part(GRIP_R, EL_R)
        arm(sh_l, el_l, WR_L, 0.28, 0.68, True)
        arm(sh_r, el_r, WR_R, 0.62, 0.98, True)
        leg(HIP_L, KNEE_L, ANK_L, 0.06, 0.42, BOOT_L, HOLDER_L, BLADE_L)
        leg(HIP_R, KNEE_R, ANK_R, 0.30, 0.64, BOOT_R, HOLDER_R, BLADE_R)
        pants_part()
        t = torso()
        tuck(t)
        c.text(last, FONTS / "Graduate-Regular.ttf", 34, (380, 262), fill=stripe + (255,),
               stroke=trim + (255,), stroke_w=1.5, clip=t, max_w=200)
        c.text(number, FONTS / "Graduate-Regular.ttf", 104, (380, 338), fill=stripe + (255,),
               stroke=trim + (255,), stroke_w=4, clip=t, max_w=170)
        neckline(t)
        head()
    return c


# ----------------------------------------------------------- the plate, wear

@lru_cache(maxsize=2)
def plate_mask(back: bool) -> np.ndarray:
    """The die: the player (with a helmet or with hair: the union) closed up between
    the stick and the body and given a margin, and the base strip."""
    lk = {"jersey": "#888888", "stripe": "#aaaaaa", "trim": "#ffffff", "pants": "#444444"}
    a = paint_side(lk, "00", "NAME", True, HAIR[0], back=back)
    b = paint_side(lk, "00", "NAME", False, HAIR[0], back=back)
    person = a.person | b.person | a.mask(*PLATE_FILL)
    k = a.k
    close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(90 * k) | 1,) * 2)
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(44 * k) | 1,) * 2)
    p = cv2.morphologyEx(person.astype(np.uint8), cv2.MORPH_CLOSE, close)
    p = cv2.dilate(p, grow)
    plate = (p > 0) | a.base
    plate = cv2.morphologyEx(plate.astype(np.uint8), cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(24 * k) | 1,) * 2)) > 0
    plate = cv2.GaussianBlur(plate.astype(np.float32), (0, 0), 2 * k) > 0.5
    return plate


@lru_cache(maxsize=2)
def wear_masks(back: bool):
    """Where the enamel has chipped: (bare tin, rust), 0..1, shared by every figure.
    Heaviest on the base strip's edges and the tab, a little round the margin."""
    plate = plate_mask(back)
    h, w = plate.shape
    rng = np.random.default_rng(11 if back else 7)
    k = REF * SS
    dist = cv2.distanceTransform(plate.astype(np.uint8), cv2.DIST_L2, 5) / k     # reference pixels from the edge
    yy = (np.arange(h, dtype=np.float32) / k + OY)[:, None].repeat(w, 1)
    xx = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0) / k
    xx = (W * SS / k - xx if back else xx) + OX
    on_base = (yy > 726).astype(np.float32)
    on_tab = ((xx < 300) & (yy > 720)).astype(np.float32)

    def noise(sig, scale=1.0):
        n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sig * k)
        return n / (n.std() + 1e-6) * scale

    n1, n2, n3 = noise(2.0), noise(7.0), noise(3.0)
    edge = np.exp(-dist / 8.0)
    score = n1 * 0.5 + n2 * 0.8 + edge * (0.35 + 2.3 * on_base + 2.2 * on_tab) + on_tab * 0.9
    chips = np.clip((score - 2.45) * 2.5, 0, 1) * plate
    # a few specks over the strip, a few scratches on the figure
    specks = np.clip((noise(1.2) - 3.1) * 2.0, 0, 1) * plate * on_base
    chips = np.maximum(chips, specks)
    sc = np.zeros((h, w), np.uint8)
    for _ in range(5):
        x0, y0 = rng.uniform(260, 600), rng.uniform(250, 700)
        ang, ln = rng.uniform(0, np.pi), rng.uniform(14, 34)
        p0, p1 = (x0 - OX) * k, (y0 - OY) * k
        if back:
            p0 = W * SS - p0
        cv2.line(sc, (int(p0), int(p1)), (int(p0 + ln * k * np.cos(ang)), int(p1 + ln * k * np.sin(ang))), 255,
                 1, cv2.LINE_AA)
    chips = np.maximum(chips, sc.astype(np.float32) / 255 * 0.45 * plate)
    rust = chips * np.clip(n3 * 0.8 + on_base * 0.9 + on_tab * 0.4 - 0.2, 0, 1)
    tin = np.clip(chips - rust, 0, 1)
    return tin, rust


def finish(c: Canvas, back: bool) -> Image.Image:
    """The plate in white enamel round the player, the die-cut edge, the player's
    painted contour, the wear, the print's grain; alpha is the plate."""
    plate = plate_mask(back)
    rgb = c.rgb.copy()
    painted = c.person | c.base | (rgb.sum(axis=2) > 0)
    margin = plate & ~painted
    # the margin: white enamel, a cool grey shadow tucked in along the player
    rgb[margin] = np.array(WHITE, np.float32) / 255
    near = cv2.GaussianBlur(c.person.astype(np.float32), (0, 0), 6 * c.k)
    rgb = rgb * (1 - (0.22 * near * margin)[..., None]) + \
        (np.array((150, 160, 178), np.float32) / 255 * (0.22 * near * margin)[..., None])
    # the player's contour, a soft dark line
    ring = cv2.dilate(c.person.astype(np.uint8), np.ones((3, 3), np.uint8)) & ~c.person
    ring = cv2.GaussianBlur(ring.astype(np.float32), (0, 0), 0.7 * c.k)
    rgb = rgb * (1 - 0.55 * ring[..., None]) + np.array(INK, np.float32) / 255 * 0.55 * ring[..., None]
    # the die-cut edge: the enamel turns grey as it rolls over the edge
    dist = cv2.distanceTransform(plate.astype(np.uint8), cv2.DIST_L2, 5)
    lip = np.exp(-dist / (3.0 * c.k)) * plate
    rgb = rgb * (1 - 0.35 * lip[..., None]) + np.array((120, 122, 128), np.float32) / 255 * 0.35 * lip[..., None]
    # wear: chipped to the tin, or rusted; the paint's broken edge a little dark
    tin, rust = wear_masks(back)
    broken = np.clip(cv2.GaussianBlur(tin + rust, (0, 0), 1.6 * c.k) * 1.6 - (tin + rust), 0, 1)
    rgb = rgb * (1 - 0.35 * broken[..., None])
    speck = np.clip(cv2.GaussianBlur(c.rng.normal(0, 1, tin.shape).astype(np.float32), (0, 0), 0.8 * c.k) * 2, -1, 1)
    rust_col = (np.array(RUST, np.float32) / 255)[None, None] * (1 + 0.25 * speck[..., None]) * (1 - 0.35 * (speck > 0.6)[..., None])
    rgb = rgb * (1 - rust[..., None]) + rust_col * rust[..., None]
    rgb = rgb * (1 - tin[..., None]) + np.array(TIN, np.float32) / 255 * tin[..., None]
    # the print: slightly uneven ink, a fine grain
    g = cv2.GaussianBlur(c.rng.normal(0, 1, (c.h // 8, c.w // 8)).astype(np.float32), (0, 0), 2)
    g = cv2.resize(g, (c.w, c.h))
    fine = c.rng.normal(0, 0.012, (c.h, c.w)).astype(np.float32)
    rgb = np.clip(rgb * (1 + 0.04 * g[..., None]) + fine[..., None], 0, 1)
    rgba = np.dstack([rgb * plate[..., None], plate.astype(np.float32)]) * 255
    return Image.fromarray(rgba.astype(np.uint8), "RGBA").resize((W, H), Image.LANCZOS)


def relief_image(c: Canvas, back: bool) -> np.ndarray:
    plate = plate_mask(back)
    r = c.relief * plate + plate * 0.12
    r = cv2.GaussianBlur(r, (0, 0), 2.0 * c.k)
    return cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)


def silhouette() -> dict:
    """The plate's outline in metres, origin at the rod on the ice."""
    a = cv2.resize(plate_mask(False).astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_AREA) > 127
    cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.8, True)[:, 0, :].astype(float)
    px0 = (PIVOT_REF - OX) * REF
    py0 = (PLATE_BOT - OY) * REF + LIFT * PX_PER_M
    m = 1 / PX_PER_M
    pts = [((x - px0) * m, (py0 - y) * m) for x, y in c]
    blade = ((BLADE_REF - PIVOT_REF) * M_PER_REF, LIFT)
    xs = [p[0] for p in pts]
    return {"points": pts, "px_per_m": PX_PER_M, "pivot_px": [px0, py0], "canvas": [W, H],
            "blade_m": blade, "extent_x": [min(xs), max(xs)], "height": max(p[1] for p in pts),
            "tube": {"x0": (TUBE[0] - PIVOT_REF) * M_PER_REF, "x1": (TUBE[1] - PIVOT_REF) * M_PER_REF,
                     "top": (PLATE_BOT - TUBE_PARTS[0][0]) * M_PER_REF + LIFT,
                     "parts": [[(PLATE_BOT - y1) * M_PER_REF + LIFT, (PLATE_BOT - y0) * M_PER_REF + LIFT]
                               for y0, y1 in TUBE_PARTS]}}


def shared_maps():
    """The die's relief and the paint wear, shared by every figure (front | back)."""
    lk = {"jersey": "#888888", "stripe": "#aaaaaa", "trim": "#ffffff", "pants": "#444444"}
    rel, wear = [], []
    for back in (False, True):
        c = paint_side(lk, "00", "NAME", False, HAIR[0], back=back)
        rel.append(relief_image(c, back))
        tin, rust = wear_masks(back)
        wear.append(cv2.resize(tin, (W, H), interpolation=cv2.INTER_AREA))
    rel = np.hstack(rel)
    rel = (rel - rel.min()) / (np.ptp(rel) + 1e-6)
    Image.fromarray((rel * 255).astype(np.uint8)).save(ASSETS / "fig_relief.png")
    Image.fromarray((np.clip(np.hstack(wear), 0, 1) * 255).astype(np.uint8)).save(ASSETS / "fig_wear.png")


CARD_PX = (1200, 288)     # 0.15 x 0.036 m (build_scene: CARD_W, CARD_H)


def card(lk: dict, name: str, number: str, abbrev: str) -> Image.Image:
    """Name plate: a team block with the sweater number and the club, the name as
    big as it will go, and a box on the right left blank for the live rating
    (with the age under it)."""
    cw, ch = CARD_PX
    jersey, stripe, trim = hex_rgb(lk["jersey"]), hex_rgb(lk["stripe"]), hex_rgb(lk["trim"])
    paper = np.full((ch, cw, 3), (243, 236, 216), np.float32)
    rng = np.random.default_rng(int(hashlib.md5(name.encode()).hexdigest()[:6], 16))
    paper += rng.normal(0, 2.5, paper.shape)
    im = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    bw = 236
    d.rectangle([0, 0, bw, ch], fill=jersey)
    d.rectangle([bw, 0, bw + 10, ch], fill=stripe)
    d.rectangle([bw + 10, 0, bw + 16, ch], fill=trim)
    fnum = ImageFont.truetype(str(FONTS / "Graduate-Regular.ttf"), 128 if len(number) < 2 else 112)
    d.text((bw / 2, 118), number, font=fnum, fill=stripe, anchor="mm", stroke_width=4, stroke_fill=trim)
    fab = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), 50)
    d.text((bw / 2, 236), abbrev, font=fab, fill=trim if trim != jersey else stripe, anchor="mm")
    box_x0 = 948
    size = 210
    while size > 60:
        fn = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), size)
        bb = d.textbbox((0, 0), name, font=fn)
        if bb[2] - bb[0] <= box_x0 - bw - 60 and bb[3] - bb[1] <= ch - 50:
            break
        size -= 4
    bb = d.textbbox((0, 0), name, font=fn)
    d.text((bw + 36 - bb[0], ch / 2 - (bb[1] + bb[3]) / 2), name, font=fn, fill=(26, 24, 22))
    d.rounded_rectangle([box_x0, 16, cw - 16, ch - 16], radius=20, fill=(250, 246, 232), outline=(26, 24, 22), width=7)
    d.rectangle([0, 0, cw - 1, ch - 1], outline=(26, 24, 22), width=6)
    return im


@lru_cache(maxsize=1)
def player_info() -> dict:
    p = OUT / "players.json"
    return json.loads(p.read_text()) if p.exists() else {}


def kit_for(pid: str, debut: int, year: int | None = None, with_likeness=True) -> dict:
    """His own things: his likeness, his build, the stick
    of the look's years (year), Gretzky's tuck."""
    info = player_info().get(pid, {})
    year = debut if year is None else year
    kit = {"pid": pid,
           "stick": "composite" if year >= COMPOSITE_FROM else "alloy" if year >= ALLOY_FROM else "wood",
           "tuck": f"{info.get('first')} {info.get('last')}" == "Wayne Gretzky"}
    if with_likeness:
        kit["likeness"] = likeness(pid)
    if info.get("height") and info.get("weight"):
        bmi = 703.0 * info["weight"] / info["height"] ** 2
        kit["build"] = float(np.clip(1 + (bmi - 25.5) * 0.03, 0.9, 1.12))
    return kit


def paint_look(job):
    pid, lid, lk, number, last, card_name, helmet, hair, seed, vintage, debut, year = job
    team = lid.split("_")[0]
    kit = kit_for(pid, debut, year)
    if kit["likeness"] is not None:                 # the back of his head in his own hair colour
        hair = "#%02x%02x%02x" % tuple(int(v) for v in kit["likeness"]["hair"])
    elif faces().get(pid, {}).get("hair"):
        hair = faces()[pid]["hair"]
    sheet = Image.new("RGBA", (2 * W, H))
    for i, back in enumerate((False, True)):
        c = paint_side(lk, number, last, helmet, hair, back=back, seed=seed + i, team=team, vintage=vintage, kit=kit)
        sheet.paste(finish(c, back), (i * W, 0))
    sheet.save(ASSETS / f"fig_{pid}_{lid}.png", optimize=False)
    card(lk, card_name, number, team).save(ASSETS / f"card_{pid}_{lid}.png")
    return pid


def main():
    from multiprocessing import Pool
    race = json.loads((OUT / "race.json").read_text())
    ASSETS.mkdir(parents=True, exist_ok=True)
    sil = silhouette()
    (ASSETS / "silhouette.json").write_text(json.dumps(sil))
    print(f"plate {sil['extent_x'][0]:.4f}..{sil['extent_x'][1]:.4f} m along x, {sil['height']:.4f} m tall; "
          f"blade {sil['blade_m'][0]:.4f} m ahead of the rod (race.py BLADE[0], FIG_X)")
    shared_maps()
    jobs = []
    for pid, p in race["players"].items():
        number = str(p["number"] or NUMBER_FIX.get(p["name"], ""))
        debut = race["seasons"][min(int(k) for k in p["seasons"])]
        helmet = HELMETS and (debut >= HELMET_FROM or p["name"] in HELMET_ANYWAY)
        hair = HAIR[int(hashlib.md5(pid.encode()).hexdigest(), 16) % len(HAIR)]
        for lid, lk in p["looks"].items():
            team, y0 = lid.split("_")[0], int(lid.split("_")[1])
            used = sorted(race["seasons"][int(i)] for i, sv in p["seasons"].items()
                          if sv["team"] == team and race["seasons"][int(i)] >= y0) or [y0]
            jobs.append((pid, lid, lk, number, p["last"], p.get("card") or p["last"], helmet, hair, int(pid) % 1000,
                         debut < TAN_GLOVES_BEFORE, debut, used[len(used) // 2]))
    with Pool() as pool:
        for i, _ in enumerate(pool.imap_unordered(paint_look, jobs), 1):
            if i % 25 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print(f"{len(jobs)} figure prints in {ASSETS}")


def sample(out=None):
    from team_colors import look
    ASSETS.mkdir(parents=True, exist_ok=True)
    tiles = []
    for team, s, num, last, helm, vint in [("MTL", 1955, "9", "RICHARD", False, True), ("DET", 1952, "9", "HOWE", False, True),
                                          ("BOS", 1970, "4", "ORR", False, False), ("EDM", 1983, "99", "GRETZKY", True, False),
                                          ("PIT", 1988, "66", "LEMIEUX", True, False), ("EDM", 2022, "97", "MCDAVID", True, False)]:
        lk = look(team, s)
        for back in (False, True):
            tiles.append(finish(paint_side(lk, num, last, helm, HAIR[1], back, team=team, vintage=vint), back))
    sheet = Image.new("RGBA", (W * 6, H * 2), (110, 110, 110, 255))
    for i, t in enumerate(tiles):
        sheet.alpha_composite(t, ((i // 2) * W, (i % 2) * H))
    sheet.convert("RGB").resize((W * 3, H)).save(out or ASSETS / "sample_figures.png")
    print("samples written")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--silhouette":
        ASSETS.mkdir(parents=True, exist_ok=True)
        (ASSETS / "silhouette.json").write_text(json.dumps(silhouette()))
    elif len(sys.argv) > 1 and sys.argv[1] == "--sample":
        sample(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        main()
