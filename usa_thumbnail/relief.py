"""Height map for the carved astrolabe band of the thumbnail: American icons in relief between swirls and stars.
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

# ---- icons, each drawn in a unit box (0..1 x 0..1, y down) at (ox, oy) scaled by k pixels -------------------
def liberty_bell(ox, oy, k):
    poly([(0.18, 0.02), (0.82, 0.02), (0.82, 0.10), (0.18, 0.10)], ox, oy, k)            # the yoke
    prof = [(0.00, 0.20), (0.06, 0.25), (0.20, 0.28), (0.40, 0.30), (0.60, 0.35), (0.78, 0.43), (0.88, 0.50),
            (0.94, 0.55), (1.00, 0.55)]
    L = [(0.5 - w, 0.12 + y * 0.86) for y, w in prof]; R = [(0.5 + w, 0.12 + y * 0.86) for y, w in reversed(prof)]
    poly(L + R, ox, oy, k)
    circ(0.5, 0.14, 0.21, ox, oy, k)                                                        # the crown, rounded
    for y in (0.30, 0.34, 0.86, 0.90): line([(0.5 - 0.42 * (0.6 + y * 0.5), y), (0.5 + 0.42 * (0.6 + y * 0.5), y)], ox, oy, k, 0.012)
    line([(0.42, 0.98), (0.45, 0.80), (0.41, 0.66), (0.46, 0.52), (0.44, 0.44)], ox, oy, k, 0.03, v=40)   # the crack

def capitol(ox, oy, k):
    poly([(0.00, 0.80), (1.00, 0.80), (1.00, 1.00), (0.00, 1.00)], ox, oy, k)               # the long wings
    poly([(0.30, 0.66), (0.70, 0.66), (0.70, 0.80), (0.30, 0.80)], ox, oy, k)               # the centre block
    poly([(0.40, 0.66), (0.50, 0.60), (0.60, 0.66)], ox, oy, k)                             # pediment
    poly([(0.36, 0.50), (0.64, 0.50), (0.64, 0.62), (0.36, 0.62)], ox, oy, k)               # the drum
    pts = [(0.5 + 0.27 * math.cos(a), 0.50 - 0.27 * math.sin(a)) for a in np.linspace(0, math.pi, 40)]
    poly(pts, ox, oy, k)                                                                    # the dome
    poly([(0.47, 0.17), (0.53, 0.17), (0.53, 0.25), (0.47, 0.25)], ox, oy, k)               # lantern
    circ(0.5, 0.16, 0.035, ox, oy, k); poly([(0.49, 0.03), (0.51, 0.03), (0.515, 0.13), (0.485, 0.13)], ox, oy, k)
    for i in range(9): line([(0.38 + i * 0.03, 0.51), (0.38 + i * 0.03, 0.61)], ox, oy, k, 0.008)    # columns
    for i in range(16):
        x = 0.03 + i * 0.0625
        if 0.29 < x < 0.71: continue
        line([(x, 0.84), (x, 0.96)], ox, oy, k, 0.012)                                      # windows of the wings
    for a in np.linspace(0.25, math.pi - 0.25, 6):
        line([(0.5 + 0.12 * math.cos(a), 0.50 - 0.12 * math.sin(a)), (0.5 + 0.26 * math.cos(a), 0.50 - 0.26 * math.sin(a))], ox, oy, k, 0.008)

def liberty(ox, oy, k):                                                                     # Statue of Liberty
    poly([(0.22, 1.00), (0.78, 1.00), (0.70, 0.80), (0.30, 0.80)], ox, oy, k)               # pedestal
    poly([(0.36, 0.80), (0.64, 0.80), (0.60, 0.72), (0.40, 0.72)], ox, oy, k)
    poly([(0.40, 0.72), (0.62, 0.72), (0.58, 0.40), (0.56, 0.30), (0.44, 0.30), (0.41, 0.42), (0.38, 0.55)], ox, oy, k)   # robe
    circ(0.50, 0.255, 0.055, ox, oy, k)                                                     # head
    for i in range(7):                                                                      # the crown's rays
        a = math.pi * (0.15 + 0.7 * i / 6)
        poly([(0.50 + 0.05 * math.cos(a + 0.12), 0.25 - 0.05 * math.sin(a + 0.12)), (0.50 + 0.13 * math.cos(a), 0.25 - 0.13 * math.sin(a)),
              (0.50 + 0.05 * math.cos(a - 0.12), 0.25 - 0.05 * math.sin(a - 0.12))], ox, oy, k)
    poly([(0.55, 0.34), (0.60, 0.33), (0.66, 0.10), (0.62, 0.09)], ox, oy, k)               # raised right arm
    poly([(0.60, 0.10), (0.69, 0.10), (0.67, 0.06), (0.62, 0.06)], ox, oy, k)               # torch cup
    pts = [(0.645 + 0.035 * math.sin(a), 0.045 - 0.04 * (1 - math.cos(a)) * (0.6 if abs(a) < 2 else 1)) for a in np.linspace(-math.pi, math.pi, 30)]
    poly([(0.61, 0.06), (0.645, -0.04), (0.68, 0.06)], ox, oy, k)                           # flame
    poly([(0.36, 0.44), (0.44, 0.40), (0.46, 0.52), (0.37, 0.55)], ox, oy, k)               # tablet
    for y0, x0, x1 in ((0.50, 0.44, 0.58), (0.60, 0.42, 0.59), (0.68, 0.42, 0.61)):
        line([(x0, y0), (0.5, y0 + 0.02), (x1, y0)], ox, oy, k, 0.010)                     # folds of the robe

def wagon(ox, oy, k):
    pts = [(0.12, 0.62)] + [(0.5 + 0.40 * math.cos(a), 0.62 - 0.42 * math.sin(a)) for a in np.linspace(math.pi * 0.95, math.pi * 0.05, 40)] + [(0.88, 0.62)]
    poly(pts, ox, oy, k)                                                                     # the canvas bonnet
    for x in (0.30, 0.50, 0.70): line([(x, 0.25 if x == 0.5 else 0.30), (x, 0.60)], ox, oy, k, 0.012)   # hoops
    poly([(0.10, 0.62), (0.90, 0.62), (0.88, 0.74), (0.12, 0.74)], ox, oy, k)               # the box
    for cx, r in ((0.24, 0.13), (0.76, 0.15)):
        ring(cx, 0.84, r, 0.035, ox, oy, k, v=HI); circ(cx, 0.84, 0.03, ox, oy, k)
        for a in np.linspace(0, math.pi, 4, endpoint=False):
            line([(cx - r * math.cos(a), 0.84 - r * math.sin(a)), (cx + r * math.cos(a), 0.84 + r * math.sin(a))], ox, oy, k, 0.015, v=HI)
    line([(0.90, 0.70), (1.05, 0.78)], ox, oy, k, 0.025, v=HI)                              # the tongue

def locomotive(ox, oy, k):
    poly([(0.18, 0.45), (0.80, 0.45), (0.80, 0.70), (0.18, 0.70)], ox, oy, k)               # boiler
    poly([(0.66, 0.25), (0.98, 0.25), (0.98, 0.72), (0.66, 0.72)], ox, oy, k)               # cab
    poly([(0.62, 0.20), (1.00, 0.20), (1.00, 0.27), (0.62, 0.27)], ox, oy, k)               # cab roof
    poly([(0.22, 0.45), (0.32, 0.45), (0.36, 0.20), (0.18, 0.20)], ox, oy, k)               # the funnel stack
    poly([(0.15, 0.14), (0.39, 0.14), (0.36, 0.20), (0.18, 0.20)], ox, oy, k)
    circ(0.48, 0.42, 0.06, ox, oy, k)                                                       # the dome
    poly([(0.02, 0.86), (0.18, 0.62), (0.20, 0.86)], ox, oy, k)                             # cowcatcher
    poly([(0.10, 0.70), (0.98, 0.70), (0.98, 0.76), (0.10, 0.76)], ox, oy, k)               # running board
    for cx, r in ((0.30, 0.10), (0.55, 0.13), (0.84, 0.13)):
        circ(cx, 0.85, r, ox, oy, k); ring(cx, 0.85, r * 0.65, 0.012, ox, oy, k)
    line([(0.55, 0.85), (0.84, 0.85)], ox, oy, k, 0.03, v=HI)
    line([(0.74, 0.32), (0.90, 0.32), (0.90, 0.46), (0.74, 0.46), (0.74, 0.32)], ox, oy, k, 0.012)   # window
    for c in ((0.24, 0.06, 0.06), (0.14, 0.00, 0.07), (0.02, -0.02, 0.06)): circ(c[0], c[1], c[2], ox, oy, k, v=MID)  # smoke

def rocket(ox, oy, k):                                                                     # Saturn V on its flame
    poly([(0.42, 0.20), (0.58, 0.20), (0.58, 0.76), (0.42, 0.76)], ox, oy, k)
    poly([(0.44, 0.08), (0.56, 0.08), (0.58, 0.20), (0.42, 0.20)], ox, oy, k)
    poly([(0.48, 0.00), (0.52, 0.00), (0.53, 0.08), (0.47, 0.08)], ox, oy, k)               # escape tower
    poly([(0.42, 0.66), (0.34, 0.80), (0.42, 0.76)], ox, oy, k); poly([(0.58, 0.66), (0.66, 0.80), (0.58, 0.76)], ox, oy, k)   # fins
    for y in (0.30, 0.44, 0.62): line([(0.42, y), (0.58, y)], ox, oy, k, 0.012)
    poly([(0.44, 0.76), (0.56, 0.76), (0.50, 0.98)], ox, oy, k, v=MID)                      # flame
    for c in ((0.40, 0.95, 0.07), (0.60, 0.95, 0.07), (0.30, 0.98, 0.06), (0.70, 0.98, 0.06)): circ(c[0], c[1], c[2], ox, oy, k, v=MID)

def eagle(ox, oy, k):                                                                      # a heraldic spread eagle
    for sgn in (-1, 1):
        pts = [(0.5, 0.40), (0.5 + sgn * 0.12, 0.26), (0.5 + sgn * 0.30, 0.10), (0.5 + sgn * 0.48, 0.02)]
        lo = []
        for i in range(6):                                                                  # the scalloped feathers
            x = 0.5 + sgn * (0.48 - i * 0.065); y = 0.12 + i * 0.075
            lo += [(x, y + 0.08), (x - sgn * 0.03, y + 0.03)]
        pts += lo + [(0.5 + sgn * 0.08, 0.58)]
        poly(pts, ox, oy, k)
        for i in range(5):
            x = 0.5 + sgn * (0.42 - i * 0.065)
            line([(x, 0.14 + i * 0.07), (x - sgn * 0.06, 0.24 + i * 0.07)], ox, oy, k, 0.010)
    pts = [(0.5 + 0.10 * math.cos(a), 0.52 + 0.20 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40)]
    poly(pts, ox, oy, k)                                                                    # body
    circ(0.5, 0.26, 0.065, ox, oy, k)                                                       # head
    poly([(0.53, 0.24), (0.62, 0.27), (0.54, 0.30)], ox, oy, k)                             # beak
    poly([(0.44, 0.70), (0.56, 0.70), (0.64, 0.92), (0.50, 0.86), (0.36, 0.92)], ox, oy, k) # tail
    poly([(0.42, 0.40), (0.58, 0.40), (0.58, 0.58), (0.50, 0.64), (0.42, 0.58)], ox, oy, k) # the shield
    for i in range(4): line([(0.445 + i * 0.037, 0.46), (0.445 + i * 0.037, 0.58)], ox, oy, k, 0.012)  # its stripes
    line([(0.42, 0.44), (0.58, 0.44)], ox, oy, k, 0.010)

def empire(ox, oy, k):
    for (x0, x1, y0) in ((0.30, 0.70, 0.55), (0.35, 0.65, 0.35), (0.40, 0.60, 0.22), (0.44, 0.56, 0.14), (0.47, 0.53, 0.08)):
        poly([(x0, y0), (x1, y0), (x1, 1.0), (x0, 1.0)], ox, oy, k)
    poly([(0.495, 0.00), (0.505, 0.00), (0.51, 0.08), (0.49, 0.08)], ox, oy, k)
    for i in range(6): line([(0.37 + i * 0.052, 0.38), (0.37 + i * 0.052, 0.98)], ox, oy, k, 0.010)

def bridge(ox, oy, k):                                                                     # Golden Gate
    for x in (0.25, 0.75):
        poly([(x - 0.035, 0.10), (x + 0.035, 0.10), (x + 0.04, 0.85), (x - 0.04, 0.85)], ox, oy, k)
        for y in (0.22, 0.40, 0.58): line([(x - 0.035, y), (x + 0.035, y)], ox, oy, k, 0.012)
    cab = lambda a, b, n: [(a + (b - a) * t / n, 0.12 + 0.55 * (2 * t / n - 1) ** 2 if a < 0.5 < b else 0) for t in range(n + 1)]
    line([(0.25 + 0.5 * t / 40, 0.12 + 0.50 * (1 - (2 * t / 40 - 1) ** 2) * 1.0) for t in range(41)], ox, oy, k, 0.018, v=HI)
    line([(0.0, 0.62), (0.08, 0.40), (0.25, 0.12)], ox, oy, k, 0.018, v=HI)
    line([(0.75, 0.12), (0.92, 0.40), (1.0, 0.62)], ox, oy, k, 0.018, v=HI)
    poly([(0.0, 0.62), (1.0, 0.62), (1.0, 0.68), (0.0, 0.68)], ox, oy, k)                   # the deck
    for i in range(1, 12):
        x = 0.25 + 0.5 * i / 12
        y = 0.12 + 0.50 * (1 - (2 * i / 12 - 1) ** 2)
        line([(x, y), (x, 0.62)], ox, oy, k, 0.006, v=HI)
    for i in range(6):
        y = 0.80 + i * 0.035
        line([(0.0, y), (1.0, y)], ox, oy, k, 0.006, v=MID if i % 2 else LO)               # the water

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
    circ(0, 0, 70, x, y, 1, v=HI); circ(0, 0, 52, x, y, 1, v=0); star(x, y, 40)
for x in (C0 + 30, C1 - 30):
    for y in (122, H - 122): circ(0, 0, 14, x, y, 1, v=HI)
fn = {'wagon': wagon, 'bell': liberty_bell, 'eagle': eagle, 'liberty': liberty, 'capitol': capitol, 'locomotive': locomotive,
      'bridge': bridge, 'empire': empire, 'rocket': rocket}
aspect = {'wagon': 1.05, 'bell': 0.9, 'eagle': 1.0, 'liberty': 0.62, 'capitol': 1.0, 'locomotive': 1.05, 'bridge': 1.0,
          'empire': 0.45, 'rocket': 0.42, 'swirl': 0.42, 'star': 0.30}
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
        elif it == 'star':
            star(xc, cy, 62 * sc)
            for yy in (cy - 175 * sc, cy + 175 * sc): star(xc, yy, 30 * sc, v=MID)
        else:
            fn[it](xc - kk / 2, cy - kk / 2 + 4, kk)
        x += direction * w
# outward from the panel: the left side goes back in time, the right side forward
side(['star', 'eagle', 'swirl', 'bell', 'star', 'wagon', 'swirl', 'locomotive', 'star'], 0, C0 - 90, -1)
side(['star', 'liberty', 'swirl', 'capitol', 'star', 'empire', 'swirl', 'rocket', 'star', 'bridge'], C1 + 90, W, 1)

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
