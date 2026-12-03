"""Height map for the carved astrolabe band of the thumbnail: Canadian icons in relief between swirls and stars.
White = raised gold, black = the dark carved ground. Writes band_height.png (16-bit) and band_mask.png."""
import math, sys, os
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

W, H = 6144, 768                     # the band strip (8:1)
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
S = 3                                # draw supersampled, then shrink
img = Image.new('L', (W * S, H * S), 0)
d = ImageDraw.Draw(img)
HI, MID, LO = 255, 200, 120          # relief heights: icons, swirls, grooves inside icons

def P(pts, ox, oy, k):               # unit-box points -> canvas
    return [((ox + x * k) * S, (oy + y * k) * S) for x, y in pts]

def poly(pts, ox, oy, k, v=HI): d.polygon(P(pts, ox, oy, k), fill=v)
def line(pts, ox, oy, k, w, v=LO): d.line(P(pts, ox, oy, k), fill=v, width=max(1, int(w * k * S)), joint='curve')
def circ(cx, cy, r, ox, oy, k, v=HI):
    x, y = (ox + cx * k) * S, (oy + cy * k) * S; rr = r * k * S
    d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=v)
def ring(cx, cy, r, w, ox, oy, k, v=LO):
    x, y = (ox + cx * k) * S, (oy + cy * k) * S; rr = r * k * S
    d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=v, width=max(1, int(w * k * S)))

def star(cx, cy, r, v=HI):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.40
        pts.append(((cx + rr * math.cos(a)) * S, (cy + rr * math.sin(a)) * S))
    d.polygon(pts, fill=v)

def swirl(cx, cy, r, turns=2.2, w=10, flip=1, v=MID):
    pts = []
    n = 220
    for i in range(n + 1):
        t = i / n
        a = flip * t * turns * 2 * math.pi
        rr = r * (1 - 0.85 * t)
        pts.append(((cx + rr * math.cos(a)) * S, (cy + rr * math.sin(a)) * S))
    d.line(pts, fill=v, width=int(w * S), joint='curve')
    d.ellipse([(cx - w) * S, (cy - w) * S, (cx + w) * S, (cy + w) * S], fill=v)

def vine(x0, x1, y, amp, w=9, v=MID):
    pts = [((x0 + (x1 - x0) * t / 200) * S, (y + amp * math.sin(t / 200 * 2 * math.pi)) * S) for t in range(201)]
    d.line(pts, fill=v, width=int(w * S), joint='curve')


# ---- Canadian icons, each in a unit box (0..1 x 0..1, y down) at (ox, oy) scaled by k pixels --------------------
LEAF = [(0.500, 0.000), (0.560, 0.115), (0.635, 0.085), (0.600, 0.330), (0.720, 0.190), (0.745, 0.250), (0.870, 0.225),
        (0.830, 0.360), (0.890, 0.390), (0.700, 0.545), (0.735, 0.620), (0.530, 0.600), (0.540, 0.800), (0.500, 0.800)]
LEAF = LEAF + [(1 - x, y) for (x, y) in reversed(LEAF[1:-1])] + [(0.460, 0.800), (0.470, 0.600)]
LEAF = LEAF[:len(LEAF) - 2]
_L = [(0.500, 0.000), (0.560, 0.115), (0.635, 0.085), (0.600, 0.330), (0.720, 0.190), (0.745, 0.250), (0.870, 0.225),
      (0.830, 0.360), (0.890, 0.390), (0.700, 0.545), (0.735, 0.620), (0.530, 0.600), (0.540, 0.800)]
LEAF = _L + [(0.460, 0.800)] + [(1 - x, y) for (x, y) in reversed(_L[1:-1])]


def leaf_at(cx, cy, r, v=HI):                       # canvas-space maple leaf of radius r centred at (cx, cy)
    d.polygon([((cx + (x - 0.5) * 2 * r) * S, (cy + (y - 0.42) * 2 * r) * S) for (x, y) in LEAF], fill=v)


def maple(ox, oy, k):
    poly(LEAF, ox, oy + 0.08 * k, k)


def beaver(ox, oy, k):
    poly([(0.02, 0.80), (0.98, 0.80), (0.98, 0.94), (0.02, 0.94)], ox, oy, k)               # the log
    ring(0.04, 0.87, 0.06, 0.012, ox, oy, k, v=LO); ring(0.04, 0.87, 0.03, 0.010, ox, oy, k, v=LO)
    for x in (0.25, 0.55, 0.80): line([(x, 0.82), (x + 0.06, 0.92)], ox, oy, k, 0.010)
    pts = [(0.46 + 0.27 * math.cos(a), 0.56 + 0.22 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 50)]
    poly(pts, ox, oy, k)                                                                    # the body
    circ(0.22, 0.42, 0.12, ox, oy, k)                                                       # head
    poly([(0.12, 0.40), (0.04, 0.47), (0.12, 0.52)], ox, oy, k)                             # snout
    circ(0.27, 0.31, 0.035, ox, oy, k)                                                      # ear
    circ(0.17, 0.40, 0.014, ox, oy, k, v=LO)                                                # eye
    poly([(0.68, 0.62), (0.98, 0.62), (1.00, 0.70), (0.96, 0.78), (0.68, 0.74)], ox, oy, k) # the flat tail
    for x in (0.74, 0.82, 0.90): line([(x, 0.63), (x, 0.77)], ox, oy, k, 0.008)
    for y in (0.67, 0.72): line([(0.70, y), (0.97, y)], ox, oy, k, 0.008)
    poly([(0.22, 0.56), (0.30, 0.56), (0.26, 0.74), (0.18, 0.74)], ox, oy, k)               # front paw
    for (x0, y0) in ((0.38, 0.48), (0.50, 0.58), (0.42, 0.66)): line([(x0, y0), (x0 + 0.08, y0 + 0.02)], ox, oy, k, 0.008)  # fur


def canoe(ox, oy, k):
    hull = [(0.00, 0.50), (0.06, 0.60), (0.20, 0.70), (0.80, 0.70), (0.94, 0.60), (1.00, 0.50), (0.96, 0.58), (0.50, 0.62), (0.04, 0.58)]
    hull = [(0.00, 0.48), (0.08, 0.62), (0.25, 0.72), (0.75, 0.72), (0.92, 0.62), (1.00, 0.48), (0.95, 0.60), (0.05, 0.60)]
    poly(hull, ox, oy, k)
    line([(0.05, 0.64), (0.95, 0.64)], ox, oy, k, 0.010)
    for (x, lean) in ((0.30, 1), (0.50, 1), (0.70, 1)):                                     # peg paddlers
        poly([(x - 0.045, 0.60), (x + 0.045, 0.60), (x + 0.035, 0.44), (x - 0.035, 0.44)], ox, oy, k)
        circ(x, 0.39, 0.045, ox, oy, k)
        line([(x + 0.10, 0.36), (x - 0.06, 0.86)], ox, oy, k, 0.016, v=HI)                  # paddle shaft
        poly([(x - 0.06, 0.80), (x - 0.03, 0.80), (x - 0.06, 0.94), (x - 0.10, 0.92)], ox, oy, k)
    for i in range(3):
        y = 0.80 + i * 0.05
        line([(0.0 + i * 0.05, y), (1.0 - i * 0.05, y)], ox, oy, k, 0.006, v=MID if i % 2 else LO)


def schooner(ox, oy, k):                                                                  # a Grand Banks racing schooner
    poly([(0.04, 0.70), (1.00, 0.66), (0.88, 0.82), (0.16, 0.82)], ox, oy, k)               # hull
    line([(0.10, 0.74), (0.92, 0.71)], ox, oy, k, 0.008)
    for (x, top) in ((0.40, 0.02), (0.68, 0.08)):
        line([(x, top), (x, 0.70)], ox, oy, k, 0.016, v=HI)                                  # masts
    poly([(0.42, 0.06), (0.42, 0.62), (0.64, 0.62), (0.64, 0.16)], ox, oy, k)               # mainsail (gaff)
    poly([(0.70, 0.12), (0.70, 0.62), (0.94, 0.62), (0.90, 0.22)], ox, oy, k)               # foresail
    poly([(0.38, 0.10), (0.38, 0.62), (0.10, 0.62)], ox, oy, k)                             # jib
    for y in (0.30, 0.46): line([(0.43, y), (0.63, y)], ox, oy, k, 0.006)                  # reef lines
    line([(0.68, 0.08), (1.00, 0.66)], ox, oy, k, 0.008, v=HI)
    for i in range(3):
        y = 0.86 + i * 0.045
        line([(0.0, y), (1.0, y)], ox, oy, k, 0.006, v=MID if i % 2 else LO)


def peace_tower(ox, oy, k):
    poly([(0.00, 0.78), (1.00, 0.78), (1.00, 1.00), (0.00, 1.00)], ox, oy, k)               # Centre Block
    for i in range(10):
        x = 0.05 + i * 0.1
        if 0.30 < x < 0.70: continue
        line([(x, 0.82), (x, 0.96)], ox, oy, k, 0.018)
    poly([(0.30, 0.30), (0.70, 0.30), (0.70, 1.00), (0.30, 1.00)], ox, oy, k)               # the tower
    poly([(0.26, 0.28), (0.74, 0.28), (0.74, 0.33), (0.26, 0.33)], ox, oy, k)
    ring(0.50, 0.40, 0.09, 0.015, ox, oy, k); circ(0.50, 0.40, 0.012, ox, oy, k, v=LO)       # clock
    line([(0.50, 0.40), (0.50, 0.34)], ox, oy, k, 0.010); line([(0.50, 0.40), (0.55, 0.42)], ox, oy, k, 0.010)
    for x in (0.38, 0.50, 0.62):                                                            # tall Gothic windows
        poly([(x - 0.035, 0.62), (x + 0.035, 0.62), (x + 0.035, 0.53), (x, 0.50), (x - 0.035, 0.53)], ox, oy, k, v=LO)
    poly([(0.44, 1.00), (0.56, 1.00), (0.56, 0.86), (0.50, 0.81), (0.44, 0.86)], ox, oy, k, v=LO)   # the arch
    poly([(0.30, 0.28), (0.70, 0.28), (0.52, 0.06), (0.48, 0.06)], ox, oy, k)               # copper roof
    for x in (0.31, 0.69): poly([(x - 0.03, 0.30), (x + 0.03, 0.30), (x, 0.20)], ox, oy, k) # pinnacles
    line([(0.50, 0.07), (0.50, -0.06)], ox, oy, k, 0.010, v=HI)                             # flagpole
    poly([(0.505, -0.06), (0.62, -0.04), (0.505, -0.01)], ox, oy, k)


def chateau(ox, oy, k):                                                                   # a railway-hotel chateau
    poly([(0.04, 0.55), (0.96, 0.55), (0.96, 1.00), (0.04, 1.00)], ox, oy, k)
    for (x0, x1, top, base) in ((0.04, 0.30, 0.30, 0.55), (0.70, 0.96, 0.30, 0.55), (0.36, 0.64, 0.10, 0.40)):
        poly([(x0, base), (x1, base), (x1, top + 0.12), (x0, top + 0.12)], ox, oy, k)
        poly([(x0 - 0.02, top + 0.12), (x1 + 0.02, top + 0.12), ((x0 + x1) / 2 + 0.03, top), ((x0 + x1) / 2 - 0.03, top)], ox, oy, k)
    poly([(0.36, 0.40), (0.64, 0.40), (0.64, 0.55), (0.36, 0.55)], ox, oy, k)
    for x in (0.02, 0.98, 0.33, 0.67):                                                     # turrets with candle-snuffer roofs
        poly([(x - 0.035, 0.75), (x + 0.035, 0.75), (x + 0.035, 0.42), (x - 0.035, 0.42)], ox, oy, k)
        poly([(x - 0.05, 0.42), (x + 0.05, 0.42), (x, 0.26)], ox, oy, k)
    poly([(0.46, 0.12), (0.54, 0.12), (0.50, -0.02)], ox, oy, k)
    for row in (0.62, 0.74, 0.86):
        for i in range(8):
            x = 0.10 + i * 0.115
            line([(x, row), (x, row + 0.06)], ox, oy, k, 0.016)
    for x in (0.12, 0.22, 0.78, 0.88): line([(x, 0.47), (x, 0.52)], ox, oy, k, 0.014)
    for x in (0.44, 0.50, 0.56): line([(x, 0.26), (x, 0.32)], ox, oy, k, 0.014)


def cn_tower(ox, oy, k):
    poly([(0.44, 1.00), (0.56, 1.00), (0.525, 0.34), (0.475, 0.34)], ox, oy, k)             # shaft
    poly([(0.40, 1.00), (0.44, 1.00), (0.48, 0.55)], ox, oy, k); poly([(0.60, 1.00), (0.56, 1.00), (0.52, 0.55)], ox, oy, k)  # legs
    pts = [(0.50 + 0.15 * math.cos(a), 0.33 + 0.055 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)]
    poly(pts, ox, oy, k)                                                                    # the main pod
    line([(0.36, 0.33), (0.64, 0.33)], ox, oy, k, 0.010)
    poly([(0.47, 0.28), (0.53, 0.28), (0.52, 0.20), (0.48, 0.20)], ox, oy, k)
    circ(0.50, 0.20, 0.04, ox, oy, k)                                                       # SkyPod
    poly([(0.49, 0.20), (0.51, 0.20), (0.503, 0.00), (0.497, 0.00)], ox, oy, k)            # antenna


def hockey(ox, oy, k):                                                                    # crossed sticks and a puck
    for sgn in (-1, 1):
        x0 = 0.5 - sgn * 0.38
        line([(x0, 0.04), (0.5 + sgn * 0.26, 0.80)], ox, oy, k, 0.05, v=HI)
        poly([(0.5 + sgn * 0.23, 0.74), (0.5 + sgn * 0.30, 0.80), (0.5 + sgn * 0.48, 0.80), (0.5 + sgn * 0.48, 0.86), (0.5 + sgn * 0.25, 0.86)], ox, oy, k)
        line([(x0 - sgn * 0.01, 0.10), (x0 + sgn * 0.05, 0.12)], ox, oy, k, 0.012)          # tape
    pts = [(0.50 + 0.12 * math.cos(a), 0.92 + 0.045 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)]
    poly([(0.38, 0.86), (0.62, 0.86), (0.62, 0.92), (0.38, 0.92)], ox, oy, k); poly(pts, ox, oy, k)
    pts = [(0.50 + 0.12 * math.cos(a), 0.86 + 0.045 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)]
    poly(pts, ox, oy, k, v=MID)


def lighthouse(ox, oy, k):
    poly([(0.00, 1.00), (0.12, 0.84), (0.30, 0.80), (0.70, 0.80), (0.90, 0.86), (1.00, 1.00)], ox, oy, k, v=MID)   # granite rocks
    poly([(0.34, 0.82), (0.66, 0.82), (0.60, 0.30), (0.40, 0.30)], ox, oy, k)               # tapered tower
    poly([(0.34, 0.30), (0.66, 0.30), (0.66, 0.26), (0.34, 0.26)], ox, oy, k)               # gallery
    poly([(0.41, 0.26), (0.59, 0.26), (0.59, 0.14), (0.41, 0.14)], ox, oy, k)               # lantern
    for x in (0.45, 0.50, 0.55): line([(x, 0.15), (x, 0.25)], ox, oy, k, 0.008)
    poly([(0.38, 0.14), (0.62, 0.14), (0.50, 0.05)], ox, oy, k)
    for sgn in (-1, 1):                                                                     # the beam
        poly([(0.5 + sgn * 0.10, 0.18), (0.5 + sgn * 0.50, 0.08), (0.5 + sgn * 0.50, 0.26)], ox, oy, k, v=LO)
    line([(0.47, 0.50), (0.53, 0.50)], ox, oy, k, 0.03); line([(0.46, 0.66), (0.54, 0.66)], ox, oy, k, 0.03)


# ---- layout: a smooth central panel for the title, the icons on either side ------------------------------------
cy = H / 2
for y in (34, H - 34): d.rectangle([0, (y - 12) * S, W * S, (y + 12) * S], fill=HI)    # the rims
for y in (70, H - 70): d.rectangle([0, (y - 5) * S, W * S, (y + 5) * S], fill=MID)
for x in range(0, W, 48):                                                                 # a bead border
    for y in (52, H - 52): circ(0, 0, 7, x + 24, y, 1, v=MID)
C0, C1 = W * 0.285, W * 0.715                                                             # the title panel
d.rectangle([C0 * S, 92 * S, C1 * S, (H - 92) * S], fill=0)
d.rectangle([C0 * S, 92 * S, C1 * S, (H - 92) * S], outline=HI, width=16 * S)
d.rectangle([(C0 + 30) * S, 122 * S, (C1 - 30) * S, (H - 122) * S], outline=MID, width=6 * S)
for (x, y) in ((C0, cy), (C1, cy)):                                                       # roundels on its ends
    circ(0, 0, 70, x, y, 1, v=HI); circ(0, 0, 52, x, y, 1, v=0); leaf_at(x, y, 40)
for x in (C0 + 30, C1 - 30):
    for y in (122, H - 122): circ(0, 0, 14, x, y, 1, v=HI)
fn = {'beaver': beaver, 'canoe': canoe, 'locomotive': None, 'schooner': schooner, 'peace': peace_tower, 'chateau': chateau,
      'cn': cn_tower, 'hockey': hockey, 'lighthouse': lighthouse}
aspect = {'beaver': 1.1, 'canoe': 1.3, 'locomotive': 1.05, 'schooner': 0.95, 'peace': 0.55, 'chateau': 1.0, 'cn': 0.32,
          'hockey': 0.95, 'lighthouse': 0.6, 'swirl': 0.42, 'leaf': 0.34}


def locomotive(ox, oy, k):
    poly([(0.18, 0.45), (0.80, 0.45), (0.80, 0.70), (0.18, 0.70)], ox, oy, k)
    poly([(0.66, 0.25), (0.98, 0.25), (0.98, 0.72), (0.66, 0.72)], ox, oy, k)
    poly([(0.62, 0.20), (1.00, 0.20), (1.00, 0.27), (0.62, 0.27)], ox, oy, k)
    poly([(0.22, 0.45), (0.32, 0.45), (0.36, 0.20), (0.18, 0.20)], ox, oy, k)
    poly([(0.15, 0.14), (0.39, 0.14), (0.36, 0.20), (0.18, 0.20)], ox, oy, k)
    circ(0.48, 0.42, 0.06, ox, oy, k)
    poly([(0.02, 0.86), (0.18, 0.62), (0.20, 0.86)], ox, oy, k)
    poly([(0.10, 0.70), (0.98, 0.70), (0.98, 0.76), (0.10, 0.76)], ox, oy, k)
    for cx, r in ((0.30, 0.10), (0.55, 0.13), (0.84, 0.13)):
        circ(cx, 0.85, r, ox, oy, k); ring(cx, 0.85, r * 0.65, 0.012, ox, oy, k)
    line([(0.55, 0.85), (0.84, 0.85)], ox, oy, k, 0.03, v=HI)
    line([(0.74, 0.32), (0.90, 0.32), (0.90, 0.46), (0.74, 0.46), (0.74, 0.32)], ox, oy, k, 0.012)
    for c in ((0.24, 0.06, 0.06), (0.14, 0.00, 0.07), (0.02, -0.02, 0.06)): circ(c[0], c[1], c[2], ox, oy, k, v=MID)


fn['locomotive'] = locomotive


def side(items, x0, x1, direction):
    k = (H - 230)
    tot = sum(aspect[i] * k + 50 for i in items)
    sc = min(1.0, (x1 - x0) / tot); kk = k * sc
    x = x0 if direction > 0 else x1
    flip = 1
    for it in items:
        w = (aspect[it] * k + 50) * sc
        xc = x + direction * w / 2
        if it == 'swirl':
            swirl(xc, cy - 125 * sc, 92 * sc, flip=flip, w=10); swirl(xc, cy + 125 * sc, 92 * sc, flip=-flip, w=10); flip = -flip
        elif it == 'leaf':
            leaf_at(xc, cy, 70 * sc)
            for yy in (cy - 178 * sc, cy + 178 * sc): leaf_at(xc, yy, 32 * sc, v=MID)
        else:
            fn[it](xc - kk / 2, cy - kk / 2 + 4, kk)
        x += direction * w
side(['leaf', 'beaver', 'swirl', 'canoe', 'leaf', 'locomotive', 'swirl', 'schooner', 'leaf'], 0, C0 - 90, -1)
side(['leaf', 'peace', 'swirl', 'chateau', 'leaf', 'cn', 'swirl', 'hockey', 'leaf', 'lighthouse'], C1 + 90, W, 1)

img = img.resize((W, H), Image.LANCZOS)
mask = np.asarray(img).astype(np.float32) / 255.0
soft = np.asarray(img.filter(ImageFilter.GaussianBlur(4.5))).astype(np.float32) / 255.0
round_ = np.asarray(img.filter(ImageFilter.GaussianBlur(14))).astype(np.float32) / 255.0
h = 0.55 * soft + 0.45 * np.minimum(soft, round_ * 1.6)
h = np.clip(h, 0, 1)
Image.fromarray((h * 65535).astype(np.uint16)).save(os.path.join(OUT, 'band_height.png'))
Image.fromarray((np.clip(soft * 1.15, 0, 1) * 255).astype(np.uint8)).save(os.path.join(OUT, 'band_mask.png'))
Image.fromarray((mask * 255).astype(np.uint8)).resize((W // 4, H // 4), Image.LANCZOS).save(os.path.join(OUT, 'band_preview.png'))
print('ok', W, H)
