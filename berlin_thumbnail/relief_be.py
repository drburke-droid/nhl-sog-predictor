"""Height map for the carved astrolabe band of the thumbnail: Berlin icons in relief between swirls and linden leaves.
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


# ---- Berlin icons, each in a unit box (0..1 x 0..1, y down) at (ox, oy) scaled by k pixels ---------------------

def linden_at(cx, cy, r, v=HI, veins=True, rot=-32, bract=True):
    """canvas-space linden (lime) sprig centred at (cx, cy): a heart-shaped, finely toothed leaf on its stalk,
    tilted by rot degrees, with the narrow bract and its hanging nutlets behind it (what makes it a linden)"""
    s = r / 17
    ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))

    def T(x, y):                                     # leaf space (units of s, y down, base of the stalk at 0,0) -> canvas
        return ((cx + (x * ca - y * sa) * s) * S, (cy + (x * sa + y * ca) * s) * S)
    if bract:                                        # the bract, off to one side, and three nutlets on a stalk
        bp = [(2 + 3 * math.sin(math.pi * t), 12 - 30 * t) for t in np.linspace(0, 1, 30)]
        bp += [(2 + 3 * math.sin(math.pi * t) - 4.5 * math.sin(math.pi * t), 12 - 30 * t) for t in np.linspace(1, 0, 30)]
        d.polygon([T(x + 9, y - 2) for (x, y) in bp], fill=MID if v == HI else v)
        d.line([T(10, -6), T(16, 4), T(17, 9)], fill=v, width=max(1, int(0.9 * s * S)))
        for (nx, ny) in ((15, 10), (18.5, 11), (17, 13.5)):
            x0, y0 = T(nx, ny); rr = 1.7 * s * S
            d.ellipse([x0 - rr, y0 - rr, x0 + rr, y0 + rr], fill=v)
    pts = []
    n = 260
    for i in range(n):
        t = 2 * math.pi * i / n
        hx = 16 * math.sin(t) ** 3
        hy = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)   # notch +5 .. tip -17
        if hy < -6:
            hx *= 1.0 - 0.3 * (-6 - hy) / 11.0                                                # a drawn-out tip
            hy = -6 + (hy + 6) * 1.2
        if hx < 0: hx *= 1.08                                                                 # lopsided, as linden leaves are
        saw = 1.0 + 0.035 * (1 - 2 * ((i * 34 / n) % 1.0))                                   # the fine teeth
        pts.append(T(hx * saw * 0.9, hy * saw * 0.9 - 2))
    d.polygon(pts, fill=v)
    d.line([T(0, 2.5), T(1, 9), T(3, 14)], fill=v, width=max(1, int(1.6 * s * S)))         # the stalk
    if veins:
        d.line([T(0, 2.5), T(0, -17)], fill=LO, width=max(1, int(1.2 * s * S)))
        for (y0, dx, dy) in ((0.5, 9, -6), (-4.5, 8, -6), (-9.5, 6, -5)):
            for sg in (-1, 1):
                d.line([T(0, y0), T(sg * dx, y0 + dy)], fill=LO, width=max(1, int(0.9 * s * S)))


def gate(ox, oy, k):                                                                     # the Brandenburg Gate
    poly([(0.00, 0.93), (1.00, 0.93), (1.00, 1.00), (0.00, 1.00)], ox, oy, k)               # steps
    for (x0, x1) in ((0.00, 0.14), (0.86, 1.00)):                                           # the low side halls
        poly([(x0, 0.62), (x1, 0.62), (x1, 0.93), (x0, 0.93)], ox, oy, k)
        poly([(x0 - 0.005, 0.58), (x1 + 0.005, 0.58), (x1 + 0.005, 0.63), (x0 - 0.005, 0.63)], ox, oy, k)
        for j in range(3):
            x = x0 + 0.025 + j * 0.045
            poly([(x, 0.68), (x + 0.022, 0.68), (x + 0.022, 0.93), (x, 0.93)], ox, oy, k, v=LO)
    xs = [0.155 + i * (0.690 - 0.05) / 5 for i in range(6)]                               # six Doric columns
    for x in xs:
        poly([(x, 0.45), (x + 0.05, 0.45), (x + 0.05, 0.93), (x, 0.93)], ox, oy, k)
        poly([(x - 0.008, 0.43), (x + 0.058, 0.43), (x + 0.058, 0.46), (x - 0.008, 0.46)], ox, oy, k)
        line([(x + 0.025, 0.48), (x + 0.025, 0.91)], ox, oy, k, 0.006)                        # flute
    poly([(0.13, 0.34), (0.87, 0.34), (0.87, 0.44), (0.13, 0.44)], ox, oy, k)               # entablature
    line([(0.14, 0.395), (0.86, 0.395)], ox, oy, k, 0.008)
    for i in range(16):
        x = 0.16 + i * 0.045
        line([(x, 0.40), (x, 0.43)], ox, oy, k, 0.008)                                       # triglyphs
    poly([(0.27, 0.25), (0.73, 0.25), (0.73, 0.34), (0.27, 0.34)], ox, oy, k)               # the stepped attic
    poly([(0.24, 0.30), (0.76, 0.30), (0.76, 0.34), (0.24, 0.34)], ox, oy, k)
    poly([(0.31, 0.27), (0.69, 0.27), (0.69, 0.31), (0.31, 0.31)], ox, oy, k, v=LO)          # relief panel
    # the Quadriga: four horses abreast, the chariot and Victoria with her standard
    for (hx, lean) in ((0.36, -1), (0.43, -0.4), (0.57, 0.4), (0.64, 1)):
        poly([(hx - 0.035, 0.25), (hx + 0.035, 0.25), (hx + 0.03, 0.20), (hx - 0.03, 0.20)], ox, oy, k)
        poly([(hx - 0.012, 0.21), (hx + 0.012, 0.21), (hx + 0.012 + 0.02 * lean, 0.14), (hx - 0.012 + 0.02 * lean, 0.13)], ox, oy, k)
        circ(hx + 0.022 * lean, 0.125, 0.017, ox, oy, k)                                     # head
        poly([(hx - 0.03, 0.25), (hx - 0.022, 0.25), (hx - 0.03, 0.18)], ox, oy, k)          # a raised foreleg
    poly([(0.465, 0.25), (0.535, 0.25), (0.53, 0.19), (0.47, 0.19)], ox, oy, k)               # chariot
    poly([(0.485, 0.20), (0.515, 0.20), (0.51, 0.09), (0.49, 0.09)], ox, oy, k)               # Victoria
    circ(0.50, 0.075, 0.016, ox, oy, k)
    for sg in (-1, 1):
        poly([(0.50, 0.11), (0.50 + sg * 0.08, 0.04), (0.50 + sg * 0.065, 0.13)], ox, oy, k)   # wings
    line([(0.535, 0.20), (0.535, 0.00)], ox, oy, k, 0.010, v=HI)                             # the standard
    ring(0.535, 0.015, 0.022, 0.009, ox, oy, k, v=HI)                                       # its laurel wreath


def victory_column(ox, oy, k):                                                           # the Victory Column, 'Goldelse'
    poly([(0.20, 0.90), (0.80, 0.90), (0.80, 1.00), (0.20, 1.00)], ox, oy, k)               # plinth
    poly([(0.27, 0.76), (0.73, 0.76), (0.73, 0.90), (0.27, 0.90)], ox, oy, k)               # the colonnaded hall
    for i in range(6):
        x = 0.30 + i * 0.075
        line([(x, 0.78), (x, 0.89)], ox, oy, k, 0.016)
    poly([(0.44, 0.76), (0.56, 0.76), (0.545, 0.30), (0.455, 0.30)], ox, oy, k)             # the shaft
    for y in (0.66, 0.54, 0.42):                                                             # the gilded bands
        poly([(0.42, y), (0.58, y), (0.58, y + 0.035), (0.42, y + 0.035)], ox, oy, k)
        for x in (0.45, 0.50, 0.55): line([(x, y + 0.005), (x, y + 0.03)], ox, oy, k, 0.008)
    poly([(0.41, 0.27), (0.59, 0.27), (0.59, 0.30), (0.41, 0.30)], ox, oy, k)               # capital
    poly([(0.465, 0.27), (0.535, 0.27), (0.515, 0.13), (0.485, 0.13)], ox, oy, k)            # Victoria
    circ(0.50, 0.11, 0.02, ox, oy, k)
    for sg in (-1, 1):
        poly([(0.50, 0.16), (0.50 + sg * 0.15, 0.03), (0.50 + sg * 0.11, 0.16), (0.50 + sg * 0.05, 0.20)], ox, oy, k)  # wings
    line([(0.51, 0.15), (0.60, 0.07)], ox, oy, k, 0.016, v=HI)                               # the raised wreath
    ring(0.615, 0.055, 0.025, 0.010, ox, oy, k, v=HI)


def tv_tower(ox, oy, k):                                                                 # the Fernsehturm
    poly([(0.30, 0.93), (0.70, 0.93), (0.70, 1.00), (0.30, 1.00)], ox, oy, k)               # the pavilion
    for i in range(3):
        x = 0.32 + i * 0.12
        poly([(x, 0.93), (x + 0.06, 0.88), (x + 0.12, 0.93)], ox, oy, k)                      # its folded roof
    poly([(0.455, 0.93), (0.545, 0.93), (0.522, 0.38), (0.478, 0.38)], ox, oy, k)           # the shaft
    circ(0.50, 0.31, 0.095, ox, oy, k)                                                       # the sphere
    for y in (0.29, 0.325): line([(0.41, y), (0.59, y)], ox, oy, k, 0.012)                   # its window band
    for x in (0.45, 0.50, 0.55): line([(x, 0.225), (x, 0.395)], ox, oy, k, 0.006)
    poly([(0.485, 0.22), (0.515, 0.22), (0.512, 0.15), (0.488, 0.15)], ox, oy, k)
    poly([(0.494, 0.15), (0.506, 0.15), (0.503, 0.00), (0.497, 0.00)], ox, oy, k)           # the antenna
    for y in (0.03, 0.07, 0.11): line([(0.49, y), (0.51, y)], ox, oy, k, 0.012)


def reichstag(ox, oy, k):                                                                # the Reichstag with its glass dome
    cx = 0.5
    pts = [(cx + 0.115 * math.cos(a), 0.44 - 0.17 * math.sin(a)) for a in np.linspace(0, math.pi, 40)]
    poly(pts, ox, oy, k)                                                                    # the dome
    for f in (-0.75, -0.4, 0.0, 0.4, 0.75):                                                 # its ribs
        line([(cx + 0.115 * f, 0.44), (cx + 0.06 * f, 0.31), (cx + 0.02 * f, 0.28)], ox, oy, k, 0.007)
    for (yy, rx) in ((0.38, 0.105), (0.32, 0.08)):
        line([(cx - rx, yy), (cx + rx, yy)], ox, oy, k, 0.007)
    ring(cx, 0.275, 0.02, 0.008, ox, oy, k)
    poly([(0.06, 0.48), (0.94, 0.48), (0.94, 0.95), (0.06, 0.95)], ox, oy, k)               # the main block
    for (x0, x1) in ((0.03, 0.20), (0.80, 0.97)):                                           # corner towers
        poly([(x0, 0.32), (x1, 0.32), (x1, 0.95), (x0, 0.95)], ox, oy, k)
        poly([(x0 - 0.01, 0.30), (x1 + 0.01, 0.30), (x1 + 0.01, 0.34), (x0 - 0.01, 0.34)], ox, oy, k)
        for xx in (x0 + 0.01, x1 - 0.04): poly([(xx, 0.25), (xx + 0.03, 0.25), (xx + 0.03, 0.30), (xx, 0.30)], ox, oy, k)
        for row in (0.42, 0.58, 0.74):
            for xx in (x0 + 0.035, x0 + 0.095):
                poly([(xx, row), (xx + 0.035, row), (xx + 0.035, row + 0.08), (xx, row + 0.08)], ox, oy, k, v=LO)
    for xs in ((0.24, 0.29, 0.66, 0.71),):                                                  # the wings' windows
        for xx in xs:
            for row in (0.56, 0.72):
                poly([(xx, row), (xx + 0.03, row), (xx + 0.03, row + 0.08), (xx, row + 0.08)], ox, oy, k, v=LO)
    poly([(0.34, 0.54), (0.66, 0.54), (0.66, 0.90), (0.34, 0.90)], ox, oy, k, v=LO)        # the portico
    for i in range(6):
        x = 0.355 + i * 0.054
        poly([(x, 0.56), (x + 0.025, 0.56), (x + 0.025, 0.90), (x, 0.90)], ox, oy, k)
    poly([(0.32, 0.50), (0.68, 0.50), (0.68, 0.56), (0.32, 0.56)], ox, oy, k)
    poly([(0.31, 0.50), (0.69, 0.50), (0.50, 0.41)], ox, oy, k)                             # pediment
    line([(0.38, 0.53), (0.62, 0.53)], ox, oy, k, 0.008)                                    # the inscription
    for i in range(4): line([(0.36 + i * 0.01, 0.95 - i * 0.015), (0.64 - i * 0.01, 0.95 - i * 0.015)], ox, oy, k, 0.006)


def airlift(ox, oy, k):                                                                  # a four-engined Airlift transport
    poly([(0.10, 0.22), (0.86, 0.20), (0.93, 0.21), (0.97, 0.245), (0.93, 0.28), (0.86, 0.29), (0.10, 0.28)], ox, oy, k)  # fuselage
    poly([(0.02, 0.23), (0.12, 0.215), (0.12, 0.285), (0.04, 0.26)], ox, oy, k)            # tail cone
    poly([(0.05, 0.235), (0.07, 0.04), (0.13, 0.04), (0.20, 0.215)], ox, oy, k)              # fin
    poly([(0.00, 0.245), (0.20, 0.245), (0.20, 0.265), (0.00, 0.265)], ox, oy, k)            # tailplane
    poly([(0.40, 0.27), (0.66, 0.27), (0.66, 0.30), (0.40, 0.30)], ox, oy, k)                # the wing, edge-on
    for (x0, y0) in ((0.50, 0.265), (0.57, 0.305)):                                           # two of the four engines
        poly([(x0, y0), (x0 + 0.13, y0), (x0 + 0.14, y0 + 0.025), (x0 + 0.13, y0 + 0.05), (x0, y0 + 0.05)], ox, oy, k)
        line([(x0 + 0.15, y0 - 0.05), (x0 + 0.15, y0 + 0.10)], ox, oy, k, 0.012, v=HI)       # propeller
    for i in range(10): circ(0.32 + i * 0.05, 0.235, 0.010, ox, oy, k, v=LO)                 # windows
    poly([(0.88, 0.215), (0.93, 0.218), (0.945, 0.235), (0.88, 0.235)], ox, oy, k, v=LO)     # cockpit
    for (px, py) in ((0.22, 0.58), (0.50, 0.70), (0.80, 0.60)):                              # sweets on little parachutes
        pts = [(px + 0.075 * math.cos(a), py - 0.06 * math.sin(a)) for a in np.linspace(0, math.pi, 30)]
        poly(pts, ox, oy, k)
        for f in (-1, 0, 1): line([(px + f * 0.07, py), (px, py + 0.13)], ox, oy, k, 0.008, v=HI)
        poly([(px - 0.022, py + 0.13), (px + 0.022, py + 0.13), (px + 0.022, py + 0.17), (px - 0.022, py + 0.17)], ox, oy, k)
        line([(px - 0.05, py - 0.03), (px + 0.05, py - 0.03)], ox, oy, k, 0.006)


def wall(ox, oy, k):                                                                     # the Wall, with Berliners on top
    poly([(0.00, 0.93), (1.00, 0.93), (1.00, 1.00), (0.00, 1.00)], ox, oy, k, v=MID)
    for i in range(4):
        x0 = 0.02 + i * 0.24
        top = 0.40
        pts = [(x0, top), (x0 + 0.23, top), (x0 + 0.23, 0.93), (x0, 0.93)]
        if i == 2:                                                                           # a slab with a piece broken out
            pts = [(x0, top), (x0 + 0.08, top), (x0 + 0.11, 0.52), (x0 + 0.15, 0.47), (x0 + 0.19, 0.60), (x0 + 0.23, 0.58),
                   (x0 + 0.23, 0.93), (x0, 0.93)]
        poly(pts, ox, oy, k)
        poly([(x0 - 0.01, 0.89), (x0 + 0.24, 0.89), (x0 + 0.24, 0.93), (x0 - 0.01, 0.93)], ox, oy, k)    # the foot
    poly([(0.01, 0.33), (0.55, 0.33), (0.55, 0.40), (0.01, 0.40)], ox, oy, k)               # the round pipe on top
    poly([(0.74, 0.33), (0.99, 0.33), (0.99, 0.40), (0.74, 0.40)], ox, oy, k)
    for (x, y, w) in ((0.08, 0.55, 0.10), (0.30, 0.70, 0.12), (0.80, 0.52, 0.12)):          # graffiti
        swirl((ox + x * k), (oy + y * k), w * k * 0.45, turns=1.6, w=max(2, k * 0.006), v=LO)
    for (x0, x1, y) in ((0.05, 0.20, 0.78), (0.78, 0.95, 0.72)):
        line([(x0, y), (x0 + 0.04, y - 0.05), (x0 + 0.08, y), (x0 + 0.12, y - 0.05), (x1, y)], ox, oy, k, 0.010)
    for (x, arms) in ((0.20, 1), (0.36, 1), (0.86, 1)):                                    # peg figures, arms raised
        poly([(x - 0.03, 0.33), (x + 0.03, 0.33), (x + 0.022, 0.20), (x - 0.022, 0.20)], ox, oy, k)
        circ(x, 0.16, 0.032, ox, oy, k)
        for sg in (-1, 1): line([(x + sg * 0.018, 0.22), (x + sg * 0.06, 0.10)], ox, oy, k, 0.016, v=HI)


def trabant(ox, oy, k):                                                                  # a Trabant
    poly([(0.03, 0.56), (0.96, 0.56), (0.99, 0.66), (0.97, 0.80), (0.03, 0.80), (0.01, 0.66)], ox, oy, k)   # body
    poly([(0.22, 0.57), (0.33, 0.33), (0.70, 0.33), (0.80, 0.57)], ox, oy, k)               # cabin
    poly([(0.31, 0.54), (0.37, 0.37), (0.49, 0.37), (0.49, 0.54)], ox, oy, k, v=LO)         # windows
    poly([(0.52, 0.54), (0.52, 0.37), (0.67, 0.37), (0.75, 0.54)], ox, oy, k, v=LO)
    line([(0.03, 0.64), (0.96, 0.64)], ox, oy, k, 0.008)                                    # the crease
    line([(0.51, 0.58), (0.51, 0.78)], ox, oy, k, 0.008)                                    # door
    line([(0.56, 0.62), (0.61, 0.62)], ox, oy, k, 0.010)                                    # handle
    circ(0.955, 0.62, 0.025, ox, oy, k, v=LO)                                               # headlight
    for wx in (0.24, 0.77):
        circ(wx, 0.80, 0.13, ox, oy, k, v=0)                                                # the wheel arch
        circ(wx, 0.81, 0.11, ox, oy, k); ring(wx, 0.81, 0.065, 0.014, ox, oy, k); circ(wx, 0.81, 0.02, ox, oy, k, v=LO)
    for (x0, x1) in ((0.00, 0.08), (0.92, 1.00)): poly([(x0, 0.74), (x1, 0.74), (x1, 0.78), (x0, 0.78)], ox, oy, k)


def bear(ox, oy, k):                                                                     # the Berlin bear, walking upright
    pts = [(0.52 + 0.19 * math.cos(a), 0.54 + 0.27 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 50)]
    poly(pts, ox, oy, k)                                                                    # body
    circ(0.38, 0.22, 0.105, ox, oy, k)                                                      # head
    poly([(0.30, 0.17), (0.17, 0.22), (0.18, 0.27), (0.30, 0.30)], ox, oy, k)               # snout
    circ(0.43, 0.12, 0.04, ox, oy, k); circ(0.43, 0.12, 0.018, ox, oy, k, v=LO)             # ear
    circ(0.33, 0.19, 0.014, ox, oy, k, v=LO)                                                # eye
    poly([(0.40, 0.36), (0.48, 0.42), (0.26, 0.47), (0.17, 0.42), (0.20, 0.38)], ox, oy, k)  # raised forepaws
    poly([(0.42, 0.50), (0.48, 0.56), (0.30, 0.62), (0.22, 0.58), (0.25, 0.54)], ox, oy, k)
    for (px, py) in ((0.17, 0.40), (0.22, 0.58)):                                            # claws
        for dy in (-0.02, 0.0, 0.02): line([(px, py + dy), (px - 0.04, py + dy - 0.01)], ox, oy, k, 0.008, v=HI)
    poly([(0.44, 0.72), (0.56, 0.74), (0.42, 0.94), (0.30, 0.94), (0.31, 0.90)], ox, oy, k) # stepping hind leg
    poly([(0.58, 0.72), (0.70, 0.72), (0.74, 0.94), (0.62, 0.94)], ox, oy, k)
    for (fx, fw) in ((0.30, 0.14), (0.61, 0.14)):
        poly([(fx, 0.93), (fx + fw, 0.93), (fx + fw, 0.97), (fx - 0.02, 0.97)], ox, oy, k)
    circ(0.72, 0.62, 0.04, ox, oy, k)                                                       # tail
    for (x0, y0) in ((0.52, 0.40), (0.60, 0.50), (0.50, 0.60), (0.60, 0.64)):               # fur
        line([(x0, y0), (x0 + 0.05, y0 + 0.03)], ox, oy, k, 0.008)
    line([(0.40, 0.30), (0.46, 0.32)], ox, oy, k, 0.008)


def oberbaum(ox, oy, k):                                                                 # the Oberbaum Bridge over the Spree
    poly([(0.00, 0.56), (1.00, 0.56), (1.00, 0.86), (0.00, 0.86)], ox, oy, k)               # the deck and piers
    for i in range(7):                                                                       # its seven arches
        x = 0.0714 + i * 0.1428
        pts = [(x + 0.055 * math.cos(a), 0.76 - 0.07 * math.sin(a)) for a in np.linspace(0, math.pi, 24)]
        poly(pts + [(x - 0.055, 0.86), (x + 0.055, 0.86)], ox, oy, k, v=0)
        poly([(x - 0.055, 0.76), (x + 0.055, 0.76), (x + 0.055, 0.86), (x - 0.055, 0.86)], ox, oy, k, v=0)
    poly([(0.00, 0.42), (1.00, 0.42), (1.00, 0.56), (0.00, 0.56)], ox, oy, k)               # the upper (U-Bahn) deck
    for i in range(16):                                                                      # its arcade
        x = 0.03 + i * 0.0625
        if 0.39 < x < 0.61: continue
        pts = [(x + 0.018 * math.cos(a), 0.47 - 0.02 * math.sin(a)) for a in np.linspace(0, math.pi, 12)]
        poly(pts + [(x - 0.018, 0.53), (x + 0.018, 0.53)], ox, oy, k, v=LO)
    for x0 in (0.40, 0.54):                                                                  # the two towers
        poly([(x0, 0.10), (x0 + 0.06, 0.10), (x0 + 0.06, 0.56), (x0, 0.56)], ox, oy, k)
        for j in range(3): poly([(x0 + j * 0.024, 0.05), (x0 + j * 0.024 + 0.014, 0.05), (x0 + j * 0.024 + 0.014, 0.10), (x0 + j * 0.024, 0.10)], ox, oy, k)
        for y in (0.18, 0.30): poly([(x0 + 0.02, y), (x0 + 0.04, y), (x0 + 0.04, y + 0.07), (x0 + 0.02, y + 0.07)], ox, oy, k, v=LO)
    poly([(0.46, 0.20), (0.54, 0.20), (0.54, 0.24), (0.46, 0.24)], ox, oy, k)               # the bridge between them
    for i in range(3):
        y = 0.90 + i * 0.04
        line([(0.0 + i * 0.04, y), (1.0 - i * 0.04, y)], ox, oy, k, 0.006, v=MID if i % 2 else LO)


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
    circ(0, 0, 70, x, y, 1, v=HI); circ(0, 0, 52, x, y, 1, v=0); linden_at(x - 2, y + 4, 40, bract=False, rot=-20)
for x in (C0 + 30, C1 - 30):
    for y in (122, H - 122): circ(0, 0, 14, x, y, 1, v=HI)
fn = {'gate': gate, 'column': victory_column, 'airlift': airlift, 'bear': bear,
      'tv': tv_tower, 'reichstag': reichstag, 'wall': wall, 'trabant': trabant, 'oberbaum': oberbaum}
aspect = {'gate': 1.0, 'column': 0.62, 'airlift': 1.0, 'bear': 0.62, 'tv': 0.42, 'reichstag': 0.96, 'wall': 1.0,
          'trabant': 1.0, 'oberbaum': 1.0, 'swirl': 0.42, 'leaf': 0.34}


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
            linden_at(xc, cy, 84 * sc)
            for yy in (cy - 178 * sc, cy + 178 * sc): star(xc, yy, 30 * sc, v=MID)
        else:
            fn[it](xc - kk / 2, cy - kk / 2 + 4, kk)
        x += direction * w
side(['leaf', 'gate', 'swirl', 'column', 'leaf', 'airlift', 'swirl', 'bear', 'leaf'], 0, C0 - 90, -1)
side(['leaf', 'tv', 'swirl', 'reichstag', 'leaf', 'wall', 'swirl', 'trabant', 'leaf', 'oberbaum'], C1 + 90, W, 1)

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
