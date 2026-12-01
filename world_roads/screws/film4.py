"""Cam-out, fourth cut: a fast cold open, bits that visibly pop out, plain-language labels with forces put in
everyday terms, why screws are waxed and oiled, what wear does, and slower sections on how recesses are made
and why Canada uses Robertson.

    python film4.py NAME [still times...]
"""
import os, sys, math, json, functools
import numpy as np
import cv2
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import look as L
from look import W, H, FPS, smooth, ease, fade, Canvas
import views as V
import film as F1
import film2 as F2

ORDER = F2.ORDER
STEEL_CUT = (176, 178, 182)       # the screw's steel, in the drawings
TOOL = (92, 96, 104)              # punch / bit steel, in the drawings
METAL_EDGE = (60, 62, 66)


# ------------------------------------------------------------------ everyday sizes for forces and twists
def kg(newtons):
    """the mass whose weight is this force"""
    return newtons / 9.81


def push_words(F):
    """a push in newtons, put in everyday terms"""
    return f"{F:.0f} N, like resting {kg(F):.0f} kg on it"


# hand and tool twist, for the meter's scale marks (sources in SOURCES.md)
HAND_TYPICAL = 3.0       # N m: Hickok et al. 2014, means 2.6-3.0 N m on a #10 screw head, 30 mm handle
HAND_MAX = 6.0           # N m: their strongest participant 5.9; Kong & Lowe 2005, 6.0 with a 50 mm handle


class Section(L.Section):
    pass


# ================================================================== why the punches are tapered
class Taper(Section):
    """two punches, straight and tapered, pressed into a blank head and pulled back out: straight walls let the
    steel fall away from the punch (the socket comes out the wrong shape) and grip it on the way out; a taper
    keeps the steel against the punch and lets go at once"""
    name, dur = "taper", 46.0
    S = 62.0                       # px per mm
    ALPHA = 9.0                    # the drawn taper, degrees (real recesses: 3-4; drawn steeper to be seen)
    DEPTH = 2.6                    # mm the punch goes in
    TIP = 2.2                      # mm, the punch's width at its tip
    FALL = 0.32                    # mm, the steel's fall-away from a straight punch at the face (drawn large)

    # timeline
    T_IN = (2.0, 6.5)              # punch goes in
    T_FORM = (6.8, 15.0)           # what each punch has made
    T_GRIP = (15.2, 19.5)          # steel springs back and grips
    T_OUT = (20.0, 28.5)           # pulled back out
    T_TRADE = (29.0, 38.5)         # the trade-off
    T_STRAIGHT = (38.5, 46.0)      # straight walls can be made, with tricks

    def depth(self, t, straight):
        a = smooth((t - self.T_IN[0]) / (self.T_IN[1] - self.T_IN[0]))
        d = self.DEPTH * a
        if t > self.T_OUT[0]:
            u = max(0.0, min(1.0, (t - self.T_OUT[0]) / (self.T_OUT[1] - self.T_OUT[0])))
            if straight:
                lift = 6.0 * (u ** 1.6) + 0.04 * math.sin(40 * u) * (u < 0.85)     # drags, slow and jerky
            else:
                lift = 6.0 * smooth(u * 1.6)
            d = self.DEPTH - lift
        return d

    def punch_poly(self, cx, ytop, d, alpha):
        """the punch's outline (px): tip at depth d mm below the face, walls leaning alpha degrees outward"""
        S = self.S
        top = 7.0
        tb = math.tan(math.radians(alpha))
        y_tip = ytop + d * S
        hw0 = self.TIP / 2
        hw1 = hw0 + top * tb
        return [(cx - hw0 * S, y_tip), (cx + hw0 * S, y_tip), (cx + hw1 * S, y_tip - top * S), (cx - hw1 * S, y_tip - top * S)]

    def wall(self, z, dmax, tb, straight):
        """half-width of the recess at depth z (mm): the punch's own wall, plus (straight) the steel falling away
        from it, most near the face, unevenly"""
        x = self.TIP / 2 + (dmax - z) * tb
        if straight and dmax > 0:
            f = self.FALL * (dmax / self.DEPTH) * max(0.0, 1 - z / dmax) ** 1.2
            x += f * (1 + 0.25 * math.sin(z * 7.0 + 1.0))
        return x

    def blank(self, c, cx, ytop, a, straight, t):
        S = self.S
        alpha = 0.0 if straight else self.ALPHA
        tb = math.tan(math.radians(alpha))
        dmax = self.DEPTH * smooth((t - self.T_IN[0]) / (self.T_IN[1] - self.T_IN[0]))
        hw0 = self.TIP / 2
        area = dmax * (2 * hw0 + dmax * tb)            # the displaced steel rises around the recess
        bump = area / 7.0
        zs = np.linspace(0.0, dmax, 16)
        hw_top = self.wall(0.0, dmax, tb, straight)
        drag = 0.0
        if straight and t > self.T_OUT[0]:
            drag = 0.45 * smooth((t - self.T_OUT[0]) / 3.0)
        pts = [(cx - 6.0 * S, ytop + 5.5 * S), (cx - 6.0 * S, ytop)]
        for x in np.linspace(-6.0, -hw_top, 24):
            r = abs(x) - hw_top
            pts.append((cx + x * S, ytop - bump * math.exp(-(r / 1.4) ** 2) * S))
        pts.append((cx - hw_top * S, ytop - drag * S))
        for z in zs[1:]:
            pts.append((cx - self.wall(z, dmax, tb, straight) * S, ytop + z * S))
        for z in zs[::-1][:-1]:
            pts.append((cx + self.wall(z, dmax, tb, straight) * S, ytop + z * S))
        pts.append((cx + hw_top * S, ytop - drag * S))
        for x in np.linspace(hw_top, 6.0, 24):
            r = abs(x) - hw_top
            pts.append((cx + x * S, ytop - bump * math.exp(-(r / 1.4) ** 2) * S))
        pts += [(cx + 6.0 * S, ytop), (cx + 6.0 * S, ytop + 5.5 * S)]
        c.poly(pts, STEEL_CUT, a, outline=METAL_EDGE, width=3)
        c.rect((cx - 6.6 * S, ytop + 5.5 * S, cx + 6.6 * S, ytop + 6.2 * S), (52, 54, 58), a)
        return dmax, hw0

    def panel(self, c, cx, straight, t, a):
        S = self.S
        ytop = 520
        dmax, hw0 = self.blank(c, cx, ytop, a, straight, t)
        alpha = 0.0 if straight else self.ALPHA
        tb = math.tan(math.radians(alpha))
        d = self.depth(t, straight)
        c.poly(self.punch_poly(cx, ytop, d, alpha), TOOL, a, outline=(40, 42, 46), width=3)
        c.rect((cx - 460, 0, cx + 460, 262), L.BG, 1.0)               # the punch comes from the header above
        c.rect((cx - 300, 256, cx + 300, 268), (40, 42, 46), a)
        if self.T_IN[0] < t < self.T_IN[1] + 1.0:                       # steel flowing aside
            u = fade(t, self.T_IN[0] + 0.3, self.T_IN[1] + 1.0, 0.4, 0.6) * a
            for s in (-1, 1):
                c.arc_arrow((cx + s * 2.1 * S, ytop + 1.6 * S), 1.1 * S, 200 if s < 0 else -20, 120 if s < 0 else 60,
                            L.PUSH, u, 6, 18)
        # what each punch made
        uf = fade(t, self.T_FORM[0], self.T_FORM[1], 0.5, 0.5) * a
        if uf > 0:
            if straight:
                c.text((cx, ytop + 3.9 * S), "the steel falls away from the punch:", 28, (190, 40, 40), uf, "SemiBold", anchor="mm")
                c.text((cx, ytop + 4.5 * S), "a loose, uneven socket", 28, (190, 40, 40), uf, "SemiBold", anchor="mm")
            else:
                c.text((cx, ytop + 3.9 * S), "the steel stays pressed on the punch:", 28, (24, 120, 64), uf, "SemiBold", anchor="mm")
                c.text((cx, ytop + 4.5 * S), "an exact copy", 28, (24, 120, 64), uf, "SemiBold", anchor="mm")
        # the grip: squeezed steel pushing back on the punch's walls
        g = fade(t, self.T_GRIP[0], self.T_OUT[0] + (2.5 if straight else 0.6), 0.5, 0.5) * a
        if g > 0:
            for s in (-1, 1):
                for f in (0.3, 0.6, 0.9):
                    zz = f * min(d, dmax)
                    if zz <= 0 or (not straight and t > self.T_OUT[0] + 0.2):
                        continue
                    x = cx + s * (hw0 + (dmax - zz) * tb) * S
                    y = ytop + zz * S
                    c.arrow((x + s * 0.9 * S, y), (x + s * 0.12 * S, y), L.FAIL, g, 6, 16)
        if straight and t > self.T_OUT[0]:                              # rubbing on the way out
            r = fade(t, self.T_OUT[0], self.T_OUT[1] - 1.0, 0.4, 0.8) * a
            for s in (-1, 1):
                x = cx + s * (hw0 * S + 6)
                c.arrow((x, ytop + 0.4 * S), (x, ytop + 1.6 * S), L.TWIST, r, 5, 14)
        if not straight and t > self.T_OUT[0]:
            u = fade(t, self.T_OUT[0] + 0.3, self.T_OUT[1], 0.4, 0.8) * a
            c.text((cx + 1.4 * S, ytop - 1.2 * S), "a gap opens all round", 28, L.HOLD, u, "SemiBold")
        if self.T_OUT[0] - 0.5 < t < self.T_OUT[1] + 1.5:              # the pull needed to get it out
            u = fade(t, self.T_OUT[0] - 0.5, self.T_OUT[1] + 1.5, 0.5, 0.6) * a
            k = (t - self.T_OUT[0]) / (self.T_OUT[1] - self.T_OUT[0])
            if straight:
                need = 0.0 if k < 0 else (0.85 + 0.1 * math.sin(30 * k)) * (1 - smooth((k - 0.8) / 0.2))
            else:
                need = 0.0 if k < 0 else 0.85 * max(0.0, 1 - k / 0.04) if k < 0.04 else 0.0
            x, y, w = cx - 240, 858, 480
            c.rect((x - 18, y - 16, x + w + 18, y + 104), (10, 11, 13), 0.66 * u, r=10)
            c.text((x, y), self.PULL_LABEL, 22, L.INK_SOFT, u, "SemiBold", spacing=2)
            word = ("hard, all the way out" if need > 0.3 else "") if straight else ("none: it lets go at once" if k > 0.04 else "")
            c.rect((x, y + 38, x + w, y + 50), (50, 52, 56), u, r=6)
            if need > 0:
                c.rect((x, y + 38, x + max(12, w * need), y + 50), L.TWIST if straight else L.HOLD, u, r=6)
            c.text((x, y + 64), word, 26, L.TWIST if straight else L.HOLD, u, "SemiBold")

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        self.panel(c, 500, True, t, a)
        self.panel(c, 1420, False, t, a)
        c.text((W / 2, 64), "Why are the punches tapered?", 54, L.INK, a, "SemiBold", anchor="mm")
        c.text((W / 2, 112), self.SUBTITLE, 24, L.INK_SOFT, a, "Regular", anchor="mm")
        for cx, title, sub in ((500, "Straight walls", "parallel to the screw's axis"),
                               (1420, "Tapered walls", "3 to 4 degrees, as on Robertson and Phillips (drawn steeper)")):
            c.text((cx, 178), title, 40, L.INK, a, "SemiBold", anchor="mm")
            c.text((cx, 220), sub, 24, L.INK_SOFT, a, "Regular", anchor="mm")
        caps = self.captions()
        for t0, t1, lines in caps:
            u = fade(t, t0, t1, 0.4, 0.4) * a
            if u > 0:
                c.caption(lines, u, y=1040, size=32)
        u = fade(t, self.T_TRADE[0], self.T_TRADE[1], 0.6, 0.5) * a
        F2.eng(c, (380, 290, 1540, 500), "ROBERTSON'S OWN COMPANY, IN ITS PATENTS",
               ["below 3°, “the metal … will fall away from the punch”;",
                "at 3°, “it clings or precisely conforms to the forming punch”   (US 2,914,984)",
                "so its walls lean 3 to 3½°. Much more, and the bit cams out   (US 2,936,010)"], u, size=24)
        return c.frame()

    PULL_LABEL = "PULL NEEDED TO GET IT OUT"
    SUBTITLE = "a screw head cut in half as the punch goes in and comes back out · not to scale"

    def captions(self):
        return [(0.0, self.T_IN[1] + 0.2, ["Nothing is cut away. The punch squeezes the steel aside,",
                                           "and it flows up around the punch."]),
                (self.T_FORM[0], self.T_FORM[1], ["With straight walls, the steel “falls away” from the punch: the socket comes out",
                                                  "the wrong size. A punch that widens as it goes in keeps the steel pressed against it."]),
                (self.T_GRIP[0], self.T_OUT[0], ["Squeezed steel springs back and grips whatever is in it,",
                                                 "like a cork in a bottle."]),
                (self.T_OUT[0], self.T_OUT[1] + 0.4, ["Straight walls rub the whole way out: screws stick to the punch, and punches break.",
                                                      "Tapered walls let go the moment the punch lifts."]),
                (self.T_TRADE[0], self.T_TRADE[1], ["So the taper is a trade: enough to make the socket,",
                                                    "not so much that the bit climbs out."]),
                (self.T_STRAIGHT[0], self.dur, ["Straight walls can be made, with tricks: Torx's rounded lobes and pointed punch",
                                                "steer the steel outward; Pozidriv adds grooves that push it back against the punch."])]


SECTIONS = {"taper": Taper}


# ================================================================== who greases a screwdriver?
WAX_CARDS = [
    ("Drywall screws", "data sheet: “Finish: Phosphate & Oil”", "L.H. Dottie, #6 drywall screw, ASTM C1002"),
    ("SPAX wood screws", "listed as “Waxed”: a coating “with an integrated lubricant”", "Bossard catalogue"),
    ("Structural timber screws", "“anti-friction coated”", "Würth ASSY, European Technical Assessment 11/0190"),
    ("Woodworkers", "wax screws before driving them into oak, maple and cherry", "Woodsmith; Woodcraft"),
]


class Wax(Section):
    """nobody greases a bit; the screws come oiled and waxed, and that is what the slippery tests stand for"""
    name, dur = "wax", 40.0
    T_CHART = 15.0

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "OUT OF THE BOX", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        if t < self.T_CHART:
            u0 = fade(t, 0.0, self.T_CHART, 0.5, 0.5) * a
            c.text((80, 92), "Who greases a screwdriver?", 56, L.INK, u0, "SemiBold")
            c.text((80, 168), "Nobody. But the screws come slippery.", 40, L.TWIST, u0 * smooth((t - 1.6) / 0.6), "Medium")
            for k, (head, body, src) in enumerate(WAX_CARDS):
                u = u0 * smooth((t - 3.0 - 1.6 * k) / 0.6)
                y = 270 + k * 140
                c.rect((80, y, 1840, y + 118), (26, 27, 30), 0.9 * u, r=14)
                c.text((116, y + 22), head, 36, L.INK, u, "SemiBold")
                c.text((560, y + 24), body, 32, L.INK, u, "Regular")
                c.text((560, y + 72), src, 22, L.INK_SOFT, u, "Regular")
            c.caption(["Oil and wax halve the twist it takes to drive a screw into wood",
                       "(Dow Corning patent US 4,355,124: “a reduction of about 50%”). Some of it ends up in the recess."],
                      fade(t, 10.0, self.T_CHART, 0.5, 0.4) * a, y=1036, size=32)
            return c.frame()
        tt = t - self.T_CHART
        u0 = fade(t, self.T_CHART, self.dur, 0.5, 0.5) * a
        c.text((80, 92), "How slippery, and what it does", 52, L.INK, u0, "SemiBold")
        # the chart: friction across, twist to climb out up
        x0, x1, y0, y1 = 220, 1700, 740, 250
        fx = lambda m: x0 + (x1 - x0) * m / 0.25
        fy = lambda T: y0 - (y0 - y1) * T / 10.0
        # friction bands (VDI 2230 classes, as reproduced by Bossard)
        bands = [(0.018, 0.042, "grease", (150, 150, 156)), (0.04, 0.10, "wax", (200, 170, 90)),
                 (0.08, 0.16, "oiled, as delivered", (120, 170, 220)), (0.14, 0.24, "clean, dry zinc", (150, 200, 150))]
        for k, (m0, m1, lab, col) in enumerate(bands):
            ub = u0 * smooth((tt - 0.3 - 0.4 * k) / 0.5)
            yy = y0 + 56 + 44 * (k % 2)
            c.rect((fx(m0), yy, fx(m1), yy + 30), col, 0.75 * ub, r=6)
            c.text(((fx(m0) + fx(m1)) / 2, yy + 15), lab, 22, (16, 16, 18), ub, "SemiBold", anchor="mm")
        # the hand: what a person can twist with a screwdriver
        uh = u0 * smooth((tt - 2.5) / 0.6)
        c.rect((x0, fy(HAND_MAX), x1, fy(HAND_TYPICAL)), L.PUSH, 0.12 * uh)
        c.text((x1 - 10, fy(HAND_MAX) + 10), "what a hand can twist: about 3 N·m, 6 for the strongest", 24, L.PUSH, uh,
               "Medium", anchor="ra")
        # axes
        c.line([(x0, y0), (x1, y0)], L.INK_DIM, u0, 2)
        c.line([(x0, y0), (x0, y1 - 20)], L.INK_DIM, u0, 2)
        for T in (0, 2, 4, 6, 8, 10):
            c.text((x0 - 16, fy(T)), f"{T}", 22, L.INK_SOFT, u0, "Regular", anchor="rm")
        for m in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
            c.text((fx(m), y0 + 14), f"{m:.2f}", 20, L.INK_SOFT, u0 * 0.8, "Regular", anchor="ma")
        c.text((x0 - 16, y1 - 50), "twist when it climbs out, N·m", 22, L.INK_SOFT, u0, "Medium", anchor="la")
        c.text((x1, y0 - 26), "friction (μ): grip per newton of push", 22, L.INK_SOFT, u0, "Medium", anchor="ra")
        # the results: rigid steel, straight, a 100 N push (the friction runs)
        pts = []
        for d in ("phillips", "square", "slotted"):
            for m, key in ((0.03, "mu03"), (0.06, "mu06"), (0.10, "mu10")):
                js = F2.res(f"{key}_{d}")
                pts.append((d, m, js["T_fail"] if js["outcome"] == "cam-out" else None))
        for k, (d, m, T) in enumerate(pts):
            up = u0 * smooth((tt - 4.0 - 0.35 * k) / 0.5)
            if up <= 0:
                continue
            col = L.DRIVE_COL[d]
            dx = {"phillips": -14, "square": 0, "slotted": 14}[d]
            if T is not None:
                c.circle((fx(m) + dx, fy(T)), 13, col, up)
                if d == "square":
                    c.text((fx(m) + dx - 20, fy(T)), f"{V.NAMES[d]} {T:.1f}", 24, col, up, "SemiBold", anchor="rm")
                else:
                    c.text((fx(m) + dx + 20, fy(T)), f"{V.NAMES[d]} {T:.1f}", 24, col, up, "SemiBold", anchor="lm")
            else:
                c.arrow((fx(m) + dx, fy(9.0)), (fx(m) + dx, fy(10.3)), col, up, 5, 14)
                if m == 0.06 and d == "square":
                    c.text((fx(m) - 30, fy(8.7)), "Robertson, slotted: held", 22, L.HOLD, up, "Medium", anchor="ma")
        c.text((fx(0.10) + 30, fy(9.6)), "none climbed out by 10 N·m", 24, L.HOLD, u0 * smooth((tt - 8.0) / 0.5), "Medium")
        c.text((fx(0.19), fy(9.6)), "dry: none climbed out;", 24, L.HOLD, u0 * smooth((tt - 9.0) / 0.5), "Medium", anchor="ma")
        c.text((fx(0.19), fy(9.6) + 32), "the steel dents first", 24, L.HOLD, u0 * smooth((tt - 9.0) / 0.5), "Medium", anchor="ma")
        lines = [(0.5, 9.5, ["A straight bit, a firm 100 N push. The slipperier the screw, the less twist it takes to climb out.",
                             "On a waxed screw, a Phillips bit climbs out at 5 N·m: a strong hand can do that."]),
                 (9.5, self.dur - self.T_CHART, ["So nobody oils a bit, but the slippery tests stand for real screws.",
                                                 "Bit makers go the other way: Wiha coats bits for more grip, Wera embeds diamond grit."])]
        for t0, t1, ln in lines:
            c.caption(ln, fade(tt, t0, t1, 0.4, 0.4) * a, y=1036, size=30)
        return c.frame()


SECTIONS["wax"] = Wax

# ================================================================== your old screwdriver
def run_or_none(key):
    p = os.path.join(HERE, "out", "runs", key + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def climb(key):
    """the twist at which it climbed out, or None if it held"""
    js = run_or_none(key)
    if js is None:
        return "missing"
    return js["T_fail"] if js["outcome"] == "cam-out" else None


class Worn(Section):
    """bits wear: the tip wears most, which tilts the faces, and tilt is what lets a bit climb out"""
    name, dur = "worn", 46.0
    T_FACE, T_CHART = 13.0, 27.0
    ENG = True                                          # the formula box on the lean diagram
    KICKER, KICKER_COL = "YOUR OLD SCREWDRIVER", L.INK_SOFT

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < self.T_FACE:
            img = F2.still("worn")
            if img is not None:
                fr, crop = F2.kenburns(img, t, self.T_FACE, 1.0, 1.08, (0.5, 0.52), (0.5, 0.5))
            else:
                fr, crop = np.zeros((H, W, 3), np.uint8), None
            c = Canvas(L.vignette(fr, 0.3))
            c.text((80, 58), self.KICKER, 26, self.KICKER_COL, a, "SemiBold", spacing=3)
            c.text((80, 92), "Bits wear out, and wear changes their shape", 46, L.INK, a, "SemiBold")
            sm = F2.still_meta("worn")
            for k, (r, lab) in enumerate((("0.0", "new"), ("0.05", "used"), ("0.1", "worn out"))):
                if r in sm and crop is not None:
                    x, y = F2.to_frame(sm[r], crop, (img.shape[1], img.shape[0]))
                    c.label((x, y - 90), lab, a * smooth((t - 1.0 - 0.5 * k) / 0.5), 34, L.INK, anchor="ma", box=True)
            c.caption(["A professional drywaller wears out a Phillips bit in 500 to 750 screws",
                       "(Adler, Virginia Tech, 1998). The tip wears most: the wing tips round over."],
                      fade(t, 3.0, self.T_FACE, 0.5, 0.4) * a, size=34)
            return c.frame()
        c = Canvas()
        c.text((80, 58), self.KICKER, 26, self.KICKER_COL, a, "SemiBold", spacing=3)
        if t < self.T_CHART:
            tt = t - self.T_FACE
            u0 = fade(t, self.T_FACE, self.T_CHART, 0.5, 0.4) * a
            c.text((80, 92), "Wear adds lean", 52, L.INK, u0, "SemiBold")
            # one driving face, side on: new (5.2 degrees from upright) and worn back 0.1 mm at the tip over 2.5 mm
            S = 200.0                                   # px per mm (lean exaggerated 4x so it can be seen)
            ex = 4.0
            ox, oy = 820, 800                           # the face's top (2.5 mm up) is at (ox, oy - Lz * S)
            Lz = 2.5
            th_new = math.radians(5.2) * ex
            th_w = (math.radians(5.2) + math.atan(0.10 / 2.5)) * ex
            ytop = oy - Lz * S
            top = (ox, ytop)
            n_tip = (ox - math.tan(th_new) * Lz * S, oy)
            w_tip = (ox - math.tan(th_w) * Lz * S, oy)
            # the bit's metal: left of its face, from above the worn zone down to the tip
            c.poly([(ox - 640, ytop - 90), (ox, ytop - 90), top, n_tip, (ox - 640, oy)], (92, 96, 104), u0)
            c.text((ox - 600, ytop - 50), "the bit", 30, L.INK, u0, "SemiBold")
            uw = u0 * smooth((tt - 2.5) / 1.2)
            c.poly([top, n_tip, w_tip], L.TWIST, 0.85 * uw)
            c.line([top, n_tip], L.INK_SOFT, u0, 4)
            c.line([top, w_tip], L.TWIST, uw, 6)
            c.line([(ox, oy), (ox, ytop)], L.INK_DIM, u0 * 0.7, 2)
            c.text((n_tip[0] + 12, oy + 34), "new face: leans 5.2°", 30, L.INK, u0, "Medium", anchor="la")
            c.text((w_tip[0] - 12, oy + 34), "worn: 7.5°", 30, L.TWIST, uw, "SemiBold", anchor="ra")
            c.text((ox + 24, (ytop + oy) / 2 + 60), "worn away: 0.1 mm at the tip,", 26, L.TWIST, uw, "Medium")
            c.text((ox + 24, (ytop + oy) / 2 + 96), "nothing 2.5 mm up", 26, L.TWIST, uw, "Medium")
            c.text((ox + 20, oy), "tip", 26, L.INK_SOFT, u0, "Regular", anchor="lm")
            c.text((ox + 20, ytop), "2.5 mm up", 26, L.INK_SOFT, u0, "Regular", anchor="lm")
            c.text((80, 160), "one driving face of a Phillips bit, side on · tilt drawn 4× steeper", 24, L.INK_SOFT, u0, "Regular")
            ut = u0 * smooth((tt - 5.0) / 0.8)
            if not self.ENG:
                # the plain-language card instead of the formula
                c.text((1280, 300), "+2.3°", 120, L.TWIST, ut, "SemiBold")
                c.text((1280, 450), "more lean, from wearing away 0.1 mm:", 30, L.INK, ut, "Medium")
                c.text((1280, 492), "about the thickness of a sheet of paper.", 30, L.INK, ut, "Medium")
                c.text((1280, 560), "Enough to climb out of a waxed screw", 30, L.INK_SOFT, ut, "Regular")
                c.text((1280, 602), "with half the twist.", 30, L.INK_SOFT, ut, "Regular")
            else:
              F2.eng(c, (1180, 260, 1860, 560), "WHY IT MATTERS",
                   ["a bit climbs out when tan(lean) > μ",
                    ("new Phillips:  tan 5.2° = 0.09", L.INK_SOFT),
                    ("worn out:      tan 7.5° = 0.13", L.TWIST),
                    "lose 0.1 mm at the tip over 2.5 mm:",
                    "  +atan(0.1 / 2.5) = +2.3° of lean"], ut, size=24)
            c.caption(["The faces wear back most at the tip, so a worn face leans further.",
                       "And lean is exactly what lets a bit climb out."], fade(tt, 3.0, self.T_CHART - self.T_FACE, 0.5, 0.4) * a,
                      y=1036, size=34)
            return c.frame()
        # the results: new / used / worn out, waxed and oiled screws, straight, 100 N
        tt = t - self.T_CHART
        u0 = fade(t, self.T_CHART, self.dur, 0.5, 0.5) * a
        c.text((80, 92), "New, used and worn-out bits, in the simulator", 46, L.INK, u0, "SemiBold")
        c.text((80, 150), "straight, a firm 100 N push (like resting 10 kg on it) · used: worn 0.05 mm at the tip, worn out: 0.1 mm", 24,
               L.INK_SOFT, u0, "Regular")
        cols = [("new", ""), ("used", "_used05"), ("worn out", "_used10")]
        x0 = 520
        cw = 400
        for j, (lab, _) in enumerate(cols):
            c.text((x0 + j * cw + cw / 2, 226), lab, 34, L.INK, u0, "SemiBold", anchor="mm")
            c.text((x0 + j * cw + cw / 2, 262), "waxed / oiled screw", 22, L.INK_SOFT, u0, "Regular", anchor="mm")
        for i, d in enumerate(ORDER):
            y = 310 + i * 100
            ui = u0 * smooth((tt - 0.4 - 0.25 * i) / 0.5)
            c.text((80, y), V.NAMES[d], 36, L.DRIVE_COL[d], ui, "SemiBold", anchor="lm")
            for j, (lab, suf) in enumerate(cols):
                cells = []
                for m, tag, base in ((0.06, "wax", "mu06"), (0.10, "oil", "mu10")):
                    key = f"{base}_{d}" if not suf else f"{tag}{suf}_{d}"
                    cells.append(climb(key))
                txt = []
                for T in cells:
                    if T == "missing":
                        txt.append(("…", L.INK_DIM))
                    elif T is None:
                        txt.append(("held", L.HOLD))
                    else:
                        txt.append((f"{T:.1f}", L.FAIL))
                xc = x0 + j * cw + cw / 2
                c.text((xc - 16, y), txt[0][0], 34, txt[0][1], ui, "SemiBold", anchor="rm")
                c.text((xc, y), "/", 30, L.INK_DIM, ui, "Regular", anchor="mm")
                c.text((xc + 16, y), txt[1][0], 34, txt[1][1], ui, "SemiBold", anchor="lm")
        c.text((W - 80, 920), "N·m when it climbed out · held: still in at 10 N·m", 22, L.INK_SOFT, u0, "Regular",
               anchor="ra")
        ph_new, ph_w, ph_oil = climb("mu06_phillips"), climb("wax_used10_phillips"), climb("oil_used10_phillips")
        cap1 = ["Wear only hurts the drives whose walls lean: Phillips, Robertson, slotted.",
                "Pozidriv, hex and Torx stand straight, and held however worn the bit."]
        if isinstance(ph_w, float) and isinstance(ph_new, float):
            cap2 = [f"A worn-out Phillips bit pops out of a waxed screw at {ph_w:.1f} N·m, less than half of {ph_new:.1f} new"
                    + (f", and out of an oiled one at {ph_oil:.1f}." if isinstance(ph_oil, float) else "."),
                    "It chews the screw too: a socket that has slipped once takes about half the twist (Behring 2002)."]
        else:
            cap2 = ["A worn bit climbs out with less twist, and on screws where a new one held.",
                    "It chews the screw too: a socket that has slipped once takes about half the twist (Behring 2002)."]
        c.caption(cap1, fade(tt, 2.0, 9.5, 0.5, 0.4) * a, y=1036, size=30)
        c.caption(cap2, fade(tt, 9.5, self.dur - self.T_CHART, 0.5, 0.4) * a, y=1036, size=30)
        return c.frame()


SECTIONS["worn"] = Worn


# ================================================================== the race, out of the box
def twist_meter(c, x, y, T, Tfull, a, w=520, label="THE DRILL'S TWIST"):
    """the twist readout, with the range a hand can manage marked on its scale"""
    c.rect((x - 18, y - 16, x + w + 18, y + 118), (10, 11, 13), 0.7 * a, r=10)
    c.text((x, y), label, 22, L.INK_SOFT, a, "SemiBold", spacing=2)
    c.text((x + w, y - 6), "N·m", 26, L.INK_SOFT, a, "Medium", anchor="ra")
    uw = c.width("N·m", 26)
    c.text((x + w - uw - 12, y - 14), f"{T:.1f}", 44, L.TWIST, a, "SemiBold", anchor="ra")
    by = y + 62
    c.rect((x, by, x + w, by + 12), (50, 52, 56), a, r=6)
    f = max(0.0, min(1.0, T / Tfull))
    if f > 0:
        c.rect((x, by, x + max(12, w * f), by + 12), L.TWIST, a, r=6)
    h0, h1 = x + w * HAND_TYPICAL / Tfull, x + w * HAND_MAX / Tfull
    c.rect((h0, by + 18, h1, by + 24), L.PUSH, a, r=3)
    c.text(((h0 + h1) / 2, by + 30), "a hand", 20, L.PUSH, a, "Medium", anchor="ma")


class Race4(Section):
    """all six in a 2x4, a drill twisting harder and harder; the bits pop out one by one"""
    name = "race4"
    N = 870
    dur = N / FPS
    PREFIX = "race4"
    COND = ["screws as they come out of the box (waxed, μ 0.06) · the drill held 6° off",
            "a firm push: 100 N, like resting 10 kg on it · ordinary soft steel screws"]
    METER_LABEL = "THE DRILL'S TWIST"

    def frame(self, t):
        fr, i0, i1, w = F2.blended(self.PREFIX, t, self.N)
        c = Canvas(L.vignette(fr, 0.25))
        m0, m1, w = F2.lerp_meta(self.PREFIX, i0, i1, w)
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "THE RACE", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "Six screws, a drill twisting harder and harder", 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), "waxed screws · 6° off · 100 N push", 24, L.INK_SOFT, a, "Regular", anchor="ra")
        # the conditions in full, while the drill winds up
        uc = fade(t, 0.4, 7.0, 0.4, 0.4) * a
        if uc > 0:
            c.rect((80, 318, 1240, 318 + 30 + 44 * 3), (10, 11, 13), 0.82 * uc, r=14)
            for k, line in enumerate(["Screws as they come out of the box: many are sold waxed.",
                                      "The drill held 6° off, as drywallers' drills wobble.",
                                      "A firm push: 100 N, like resting 10 kg on it."]):
                c.text((110, 338 + 44 * k), line, 30, L.INK, uc, "Medium")
        if not m0:
            return c.frame()
        ts = m0["ts"] + (m1.get("ts", m0["ts"]) - m0["ts"]) * w
        Tapp = max(0.0, (ts - V.T0) * V.RATE)
        twist_meter(c, 80, 172, min(Tapp, 15.0), 15.0, a, label=self.METER_LABEL)
        out = []
        for d in ORDER:
            js = F2.res(f"{self.PREFIX}_{d}")
            if js["outcome"] != "held" and ts >= js["t_fail"]:
                out.append((js["t_fail"], d, js["T_fail"], js["outcome"]))
        out.sort(key=lambda x: x[2])
        for d in ORDER:
            h0 = m0["drives"][d]["head"]
            h1 = m1.get("drives", m0["drives"])[d]["head"]
            x = (h0[0] + (h1[0] - h0[0]) * w) * W
            y = (h0[1] + (h1[1] - h0[1]) * w) * H + 70
            js = F2.res(f"{self.PREFIX}_{d}")
            failed = js["outcome"] != "held" and ts >= js["t_fail"]
            col = L.FAIL if failed else L.DRIVE_COL[d]
            c.label((x, y), V.NAMES[d], a, 32, col, anchor="ma", weight="SemiBold", box=True)
            if failed:
                since = (ts - js["t_fail"]) * self.N / F2.RACE_SIM_SPAN() / FPS
                flash = max(0.0, 1.0 - since / 0.6)
                tag = "POPPED OUT" if js["outcome"] == "cam-out" else "STRIPPED"
                c.text((x, y + 58), tag, 28, L.FAIL, a, "Bold", anchor="ma")
                c.text((x, y + 94), f"at {js['T_fail']:.1f} N·m", 24, L.INK, a, "Medium", anchor="ma")
                if flash > 0:
                    c.circle((x, y - 110), 60 + 80 * (1 - flash), None, flash * a, outline=L.FAIL, width=6)
            else:
                T0_ = m0["drives"][d]["T"]
                T1_ = m1.get("drives", m0["drives"])[d]["T"]
                Tn = max(0.0, T0_ + (T1_ - T0_) * w)
                self.holding(c, d, x, y, Tn, ts, a)
        self.results(c, t, ts, out, a)
        # what just happened: why the first one went, and who is left at the end
        for t0, t1, ln in self.notes():
            un = fade(t, t0, t1, 0.4, 0.4) * a
            if un > 0:
                hb = 30 + 44 * len(ln)
                c.rect((80, 318, 1240, 318 + hb), (10, 11, 13), 0.82 * un, r=14)
                for k, line in enumerate(ln):
                    c.text((110, 338 + 44 * k), line, 30, L.INK, un, "Medium")
        return c.frame()

    def holding(self, c, d, x, y, Tn, ts, a):
        """the line under a screw that is still in"""
        c.text((x, y + 58), f"holding {Tn:.1f} N·m", 24, L.HOLD, a * 0.9, "Medium", anchor="ma")

    def results(self, c, t, ts, out, a):
        """the ones that are out, listed by the twist they took"""
        if out:
            yy = 290
            c.rect((W - 600, yy - 76, W - 50, yy + 44 * len(out) + 6), (10, 11, 13), 0.72 * a, r=14)
            c.text((W - 80, yy - 50), "OUT, BY THE TWIST IT TOOK", 22, L.INK_SOFT, a, "SemiBold", anchor="ra", spacing=3)
            for k, (tf, d, Tf, oc) in enumerate(out):
                c.text((W - 80, yy + k * 44), f"{k + 1}. {V.NAMES[d]}  {Tf:.1f} N·m", 30, L.DRIVE_COL[d], a, "SemiBold",
                       anchor="ra")

    def fail_time(self, d):
        j = F2.res(f"{self.PREFIX}_{d}")
        if j["outcome"] == "held":
            return None
        return (60 + (j["t_fail"] - 0.042) / F2.RACE_SIM_SPAN() * 720) / FPS

    def notes(self):
        out = []
        gone = sorted((self.fail_time(d), d) for d in ORDER if self.fail_time(d) is not None)
        if gone:
            tf, first = gone[0]
            if first == "pozidriv":
                out.append((tf + 1.6, tf + 7.0, ["Pozidriv first? Driven straight, its walls stand",
                                                 "upright and it never climbs out. Held 6° off, they",
                                                 "lean, and on a waxed screw that is enough."]))
            elif first == "phillips":
                out.append((tf + 1.6, tf + 7.0, ["Phillips first: its walls lean 4° even when it's straight."]))
        left = [V.NAMES[d] for d in ORDER if self.fail_time(d) is None]
        if left:
            out.append((self.dur - 3.6, self.dur, [f"{' and '.join(left)}: still holding when the drill",
                                                   "reached 15 N·m, more than twice what a strong",
                                                   "hand can twist."]))
        return out

    def cues(self):
        out = [(2.0, "whir", {"ct": [0, 24.0], "cT": [0, 15.0], "Tfull": 15.0, "vel": 0.5})]
        span = F2.RACE_SIM_SPAN()
        for d in ORDER:
            js = F2.res(f"{self.PREFIX}_{d}")
            if js["outcome"] != "held":
                fi = 60 + (js["t_fail"] - 0.042) / span * 720
                pan = (ORDER.index(d) - 2.5) / 3
                if js["outcome"] == "cam-out":
                    out.append((fi / FPS, "pop", {"vel": 1.0, "pan": pan}))
                    out.append((fi / FPS + 0.05, "clack", {"vel": 0.6, "pan": pan}))
                else:                                  # stripped: the steel smears rather than the bit jumping
                    out.append((fi / FPS - 0.6, "squeal", {"dur": 1.4, "vel": 0.7, "pan": pan}))
                rest = (870 - fi) / FPS - 0.5
                if rest > 0.5:
                    out.append((fi / FPS + 0.4, "chatter", {"dur": min(rest, 6.0), "rate": 9, "vel": 0.18, "pan": pan}))
        return out


SECTIONS["race4"] = Race4


# ================================================================== the cold open
def hook_text(c, s, a, y=900, size=74, col=L.INK):
    """a big line of hook text low in the frame, on a soft dark band"""
    if a <= 0:
        return
    c.caption([""], a, y=y + 40, size=size)
    c.text((W / 2, y), s, size, col, a, "Display", anchor="mm")


def race_fail_frame(prefix, d):
    js = F2.res(f"{prefix}_{d}")
    if js["outcome"] == "held":
        return None
    return 60 + (js["t_fail"] - 0.042) / F2.RACE_SIM_SPAN() * 720


class Cold(Section):
    """a fast open: a bit popping out, the cutaway, the race, Canada, the worn bit, the title"""
    name, dur = "cold4", 21.0
    BEATS = [(0.0, 3.8, "pop", "Why do screws strip?"),
             (3.8, 7.4, "cut", "We cut them in half to see."),
             (7.4, 11.8, "race", "Then twisted six of them until they popped."),
             (11.8, 15.2, "canada", "One is 11× more popular in Canada than in the US."),
             (15.2, 18.2, "worn", "And your old screwdriver makes it worse."),
             (18.2, 21.0, "title", "")]
    POP_N, POP_F0 = 150, 20

    def race_window(self):
        fs = [f for f in (race_fail_frame("race4", d) for d in ORDER) if f is not None]
        if not fs:
            return 300, 600
        return max(0, min(fs) - 25), min(869, max(fs) + 35)

    def frame(self, t):
        beat = [b for b in self.BEATS if b[0] <= t < b[1]] or [self.BEATS[-1]]
        t0, t1, kind, line = beat[0]
        u = t - t0
        if kind == "pop":
            i = self.POP_F0 + (self.POP_N - 1 - self.POP_F0) * u / (t1 - t0)
            fr, _, _, _ = F2.blended("pop_phillips", i / FPS, self.POP_N, every=1)
            c = Canvas(L.vignette(fr, 0.3))
        elif kind == "cut":
            img = F2.still("why_phillips")
            fr = F2.kenburns(img, u, t1 - t0, 1.0, 1.14, (0.52, 0.45), (0.5, 0.42))[0] if img is not None else np.zeros((H, W, 3), np.uint8)
            c = Canvas(L.vignette(fr, 0.3))
        elif kind == "race":
            f0, f1 = self.race_window()
            i = f0 + (f1 - f0) * u / (t1 - t0)
            fr, _, _, _ = F2.blended("race4", i / FPS, 870)
            c = Canvas(L.vignette(fr, 0.3))
        elif kind == "canada":
            import canada as CM
            k = ease(u / (t1 - t0))
            view = (-92 + 4 * k, 50 - 1 * k, 5200 - 600 * k)
            im, to = CM.draw(view, a_ca=0.9, a_us=0.7)
            c = Canvas(np.asarray(im))
            ub = smooth((u - 0.2) / 0.4)
            c.rect((W / 2 - 520, 150, W / 2 + 520, 580), (12, 13, 15), 0.82 * ub, r=28)
            c.text((W / 2, 340), "11×", 260, L.INK, ub, "Display", anchor="mm")
            c.text((W / 2, 525), "the square screwdriver's share of sales, Canada vs the US", 30, L.INK_SOFT, ub, "Medium", anchor="mm")
        elif kind == "worn":
            img = F2.still("worn")
            fr = F2.kenburns(img, u, t1 - t0, 1.05, 1.18, (0.5, 0.5), (0.62, 0.52))[0] if img is not None else np.zeros((H, W, 3), np.uint8)
            c = Canvas(L.vignette(fr, 0.3))
        else:
            img = F2.still("why_phillips")
            fr = F2.kenburns(img, u, t1 - t0, 1.2, 1.25)[0] if img is not None else np.zeros((H, W, 3), np.uint8)
            fr = cv2.GaussianBlur(fr, (0, 0), 14)
            c = Canvas(L.blackout(fr, 0.55))
            ua = smooth(u / 0.25)
            c.text((W / 2, 470), "CAM-OUT", 210, L.INK, ua, "Display", anchor="mm")
            c.text((W / 2, 640), "Which screw head holds best?", 48, L.TWIST, smooth((u - 0.4) / 0.4), "Medium", anchor="mm")
        if line:
            hook_text(c, line, smooth(u / 0.18) * (1 - smooth((u - (t1 - t0) + 0.12) / 0.12)))
        # a quick white flash on each cut
        if kind != "pop" and u < 0.12:
            c.flush()
            arr = np.asarray(c.base).astype(np.float32)
            arr[..., :3] = arr[..., :3] + (255 - arr[..., :3]) * (0.5 * (1 - u / 0.12))
            c.base = Image.fromarray(arr.astype(np.uint8), "RGBA")
        return c.frame()

    def cues(self):
        out = []
        # the pop up close: the bit climbs out at frame ~68 of the shot
        tp = (68 - self.POP_F0) / (self.POP_N - 1 - self.POP_F0) * 3.8
        out.append((0.0, "whir", {"ct": [0, tp + 0.1], "cT": [2.0, 6.0], "Tfull": 8.0, "vel": 0.7}))
        out.append((tp, "pop", {"vel": 1.2}))
        out.append((tp + 0.04, "clack", {"vel": 0.8}))
        for t0, t1, kind, line in self.BEATS[1:]:
            out.append((t0 - 0.2, "whoosh", {"dur": 0.4, "vel": 0.7}))
        f0, f1 = self.race_window()
        for d in ORDER:
            f = race_fail_frame("race4", d)
            if f is not None and f0 <= f <= f1:
                tt = 7.4 + (f - f0) / (f1 - f0) * 4.4
                out.append((tt, "pop", {"vel": 0.9, "pan": (ORDER.index(d) - 2.5) / 3}))
        out.append((11.9, "ding", {"vel": 0.8}))
        out.append((18.25, "pop", {"vel": 1.3}))
        return out


SECTIONS["cold4"] = Cold


# ================================================================== the scoreboard, in plain words
class Score4(Section):
    """every drive, every test, with the columns named in plain words"""
    name, dur = "score4", 24.0

    def frame(self, t):
        import analysis as A
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((W / 2, 52), "The scoreboard", 48, L.INK, a, "SemiBold", anchor="mm")
        c.text((W / 2, 98), "every test behind the race · ✓ held · ✗ failed, with the twist or push it took",
               24, L.INK_SOFT, a, "Regular", anchor="mm")
        y0 = 286
        groups = [("POPS OUT?", 620), ("WORN-OUT BIT", 905), ("DAMAGE TO THE SCREW", 1170),
                  ("SIDEWAYS", 1600)]
        for lab, x in groups:
            c.text((x, y0 - 132), lab, 19, L.INK_SOFT, a, "SemiBold", anchor="ma", spacing=2)
        cols = [("greased", 500), ("waxed", 620), ("oiled", 740)]
        for lab, x in cols:
            c.text((x, y0 - 88), lab, 24, L.INK, a, "Medium", anchor="ma")
        c.text((905, y0 - 88), "oiled screw", 24, L.INK, a, "Medium", anchor="ma")
        c.text((1070, y0 - 88), "straight", 24, L.INK, a, "Medium", anchor="ma")
        c.text((1270, y0 - 88), "6° off", 24, L.INK, a, "Medium", anchor="ma")
        c.text((1170, y0 - 56), "steel squashed aside at 6.3 N·m", 19, L.INK_SOFT, a, "Regular", anchor="ma")
        c.text((620, y0 - 56), "straight, a 100 N push", 19, L.INK_SOFT, a, "Regular", anchor="ma")
        c.text((1600, y0 - 88), "a light push", 24, L.INK, a, "Medium", anchor="ma")
        for k, d in enumerate(ORDER):
            ak = a * smooth((t - 0.8 - k * 0.35) / 0.5)
            y = y0 + k * 112
            c.rect((150, y - 12, 1770, y + 90), (24, 25, 28), 0.7 * ak, r=12)
            c.text((190, y + 40), V.NAMES[d], 38, L.DRIVE_COL[d], ak, "SemiBold", anchor="lm")
            for (lab, x), mk in zip(cols, ("mu03", "mu06", "mu10")):
                r_ = F2.res(f"{mk}_{d}")
                ok = r_["outcome"] == "held"
                F1._tick(c, (x, y + 32), ok, ak)
                if not ok:
                    c.text((x, y + 60), f"{r_['T_fail']:.1f} N·m", 20, L.FAIL, ak, "Regular", anchor="ma")
            T = climb(f"oil_used10_{d}")
            if T == "missing":
                c.text((905, y + 40), "…", 30, L.INK_DIM, ak, "Regular", anchor="mm")
            else:
                F1._tick(c, (905, y + 32), T is None, ak)
                if T is not None:
                    c.text((905, y + 60), f"{T:.1f} N·m", 20, L.FAIL, ak, "Regular", anchor="ma")
            for pre, x in (("crush", 1070), ("tilt6", 1270)):
                r_ = F2.res(f"{pre}_{d}")
                mv = A.moved_volume(f"{pre}_{d}", A.SCREW_BREAKS) * 1e3
                if r_["outcome"] == "held":
                    c.text((x, y + 40), f"{mv:.1f}" if mv >= 1 else f"{mv:.2f}", 34, L.INK, ak, "SemiBold", anchor="mm")
                else:
                    c.text((x, y + 26), "stripped", 28, L.FAIL, ak, "SemiBold", anchor="mm")
                    c.text((x, y + 60), f"at {r_['T_fail']:.1f} N·m", 20, L.FAIL, ak, "Regular", anchor="ma")
            r_ = F2.res(f"side_light_oil_{d}")
            if r_["outcome"] == "slid":
                c.text((1600, y + 26), "slid out", 28, L.FAIL, ak, "SemiBold", anchor="mm")
                c.text((1600, y + 60), f"at {r_['F_slip']:.0f} N ({r_['F_slip'] / 9.81:.1f} kg)", 20, L.FAIL, ak, "Regular",
                       anchor="ma")
            else:
                F1._tick(c, (1600, y + 28), True, ak)
                c.text((1600, y + 60), "to 150 N (15 kg)", 20, L.HOLD, ak, "Regular", anchor="ma")
        c.text((1170, y0 + 6 * 112 + 2), "in thousandths of a mm³: less is better", 20, L.INK_SOFT, a, "Regular",
               anchor="ma")
        return c.frame()

    def cues(self):
        return [(0.8 + k * 0.35, "tick", {"vel": 0.7}) for k in range(6)]


SECTIONS["score4"] = Score4


# ================================================================== how a recess is made, slower
MADE = dict(
    punch_lines=[
        (0.6, 5.6, ["Screws start as a coil of steel wire.",
                    "A machine called a header cuts off a short piece, a slug, for each screw."]),
        (5.8, 11.4, ["One blow squeezes the end of the slug into a rough head.",
                     "Nothing is cut away: the steel flows like very stiff clay."]),
        (11.6, 17.6, ["A second blow finishes the head and presses the recess in, both at once.",
                      "The punch that does it is the shape of the bit."]),
        (17.8, 24.0, ["Phillips's 1936 patent calls the punch “identical in shape” to the recess and the driver.",
                      "(Here the steel the punch pushes aside just vanishes; in a real header it flows into the head.)"])],
    cards=[
        (24.6, "The punch is the cost", [
            "Every recess is made by a punch, and punches wear out.",
            "A Phillips punch has thin fins: it “wears rapidly” and has “a high rate of breakage” (US 4,202,244).",
            "One can be worn out after 10,000 to 20,000 heads: a few hours, at 300 a minute (US 3,945,071).",
            "Torx's punch is stubby, with “no thin radial fins”: its maker promised a long life (US 3,584,667).",
            "Slots were usually sawn after heading; a slot punch is thin and short-lived (US 2,182,092)."]),
        (37.6, "Was Phillips designed to cam out?", [
            "Not at first: the 1936 patent wants “no tendency of the driver to cam out” (US 2,046,839).",
            "But the version that became the standard kept “a small amount of throw-out” on purpose,",
            "so a power driver would kick out rather than overtighten (US 2,474,994, 1949)."]),
        (50.6, "Who got paid", [
            "Phillips licensed everyone: by the mid-1960s, 160+ US and 80 foreign licensees (Rybczynski).",
            "Torx's maker still licenses its drives to 180+ companies (Camcar). The original Torx patent ran out in 1988.",
            "Torx screws and bits “may be a little more costly than Phillips” (Assembly Magazine, 2007)."])],
)


class Made(Section):
    """how a recess is made, at a walking pace: the header, the punch, what the punch costs"""
    name, dur = "made4", 62.0
    T_STILL = 24.4
    SPEED = 10.0 / 24.0               # the 10 s punch shot, slowed to fill 24 s

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < self.T_STILL:
            fr, i0, i1, w = F2.blended("punch_phillips", min(t * self.SPEED, 9.95), 300)
            c = Canvas(L.vignette(fr, 0.3))
            c.text((80, 58), "HOW A RECESS IS MADE", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
            c.text((80, 92), "Punched, not cut", 48, L.INK, a, "SemiBold")
            for t0, t1, lines in MADE["punch_lines"]:
                c.caption(lines, fade(t, t0, t1, 0.4, 0.4), size=34)
            return c.frame()
        img = F2.still("punches")
        tt = t - self.T_STILL
        fr, crop = F2.kenburns(img, tt, self.dur - self.T_STILL, 1.0, 1.06) if img is not None else (np.zeros((H, W, 3), np.uint8), None)
        c = Canvas(L.blackout(L.vignette(fr, 0.3), 0.35 * smooth((tt - 3.0) / 1.0)))
        pm = F2.still_meta("punches")
        for k, d in enumerate(ORDER):
            if d in pm and crop is not None:
                x, y = F2.to_frame(pm[f"{d}_base"], crop, (img.shape[1], img.shape[0]))
                c.label((x, y + 20), V.NAMES[d], a * smooth((tt - 0.5 - 0.3 * k) / 0.5), 28, L.DRIVE_COL[d], anchor="ma",
                        weight="SemiBold", box=True)
        cards = MADE["cards"]
        for k, (tk, head, body) in enumerate(cards):
            u = fade(t, tk, (cards[k + 1][0] if k + 1 < len(cards) else self.dur) - 0.2, 0.5, 0.4) * a
            if u <= 0:
                continue
            c.rect((140, 110, 1780, 150 + 70 + 46 * len(body)), (10, 11, 13), 0.86 * u, r=18)
            c.text((190, 150), head, 44, L.INK, u, "SemiBold")
            yy = 226
            for line in body:
                c.text((190, yy), line, 30, L.INK_SOFT, u, "Regular")
                yy += 46
        return c.frame()


SECTIONS["made4"] = Made


# ================================================================== why Canada uses Robertson, slower
CANADA4 = dict(
    pins=[(16.0, -79.87, 43.26, "Hamilton, 1907", "Robertson files his patent", 90, 110),
          (27.0, -79.88, 43.52, "Milton, 1908", "the world's first socket-screw factory", 160, -60),
          (49.0, -83.04, 42.31, "Windsor and Detroit", "Ford's Canadian and US plants", -110, -90)],
    cards=[
        (12.0, "A slip, and a square hole", [
            "Peter L. Robertson cut his hand when a screwdriver slipped out of a slotted screw.",
            "His answer: a square socket with a pointed bottom, pressed into the head cold by a punch.",
            "Patent filed October 1907, granted February 1909 (Canadian patent 116,463)."]),
        (24.0, "The first socket-screw factory", [
            "P. L. Robertson Manufacturing, Milton, Ontario, 1908: “the first firm in the world to produce socket-head screws.”",
            "His 1910 patent tapers the walls “at a very slight angle”, so the screw “may be carried upon",
            "the point of the driver” (US 1,003,657). The screw sticks to the bit: you can drive it one-handed."]),
        (36.0, "A gift to the assembly line", [
            "Square screws went in faster and didn't slip. Carmakers loved them.",
            "Fisher Body and Ford's Windsor plant took about a third of his output;",
            "Ford's Canadian plants were “reputedly saving as much as $2.60 per car” (Rybczynski)."]),
        (47.0, "Ford wanted control", [
            "Ford wanted “a big say in how and where the screws would be made”.",
            "Robertson refused (Lamb).",
            "So the square screw stayed a Canadian thing."]),
        (58.0, "Phillips licensed everyone", [
            "American Screw spent $500,000 on a way to make Phillips screws; GM used them on the 1936 Cadillac.",
            "Phillips licensed screw makers across the US, and the US went Phillips.",
            "Robertson's last patents ran out by 1930, but by then Canada's trades already used square drive."]),
        (69.0, "Today", [
            "“Home Depot reports Robertson screwdrivers account for less than 5 per cent of sales in the United",
            "States. In Canada, that figure jumps to roughly 55 per cent.” (The Globe and Mail, 2002): 11× the share.",
            "In our tests it beat Phillips everywhere, and it squashed the least steel when straight."])],
)


class Canada4(Section):
    """why Canada uses Robertson, told at a walking pace"""
    name, dur = "canada4", 80.0
    T_MAP = 10.0

    def frame(self, t):
        import canada as CM
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < self.T_MAP:
            img = F2.still("robertson")
            fr = F2.kenburns(img, t, self.T_MAP, 1.0, 1.12, (0.5, 0.5), (0.45, 0.55))[0] if img is not None else np.zeros((H, W, 3), np.uint8)
            c = Canvas(L.vignette(fr, 0.3))
            c.title("Why Canada uses Robertson", fade(t, 0.6, self.T_MAP, 0.6, 0.5), y=160, size=72)
            c.caption(["In Canada, the square screw is everywhere. In the US, almost nobody uses it.",
                       "The reason is one man, one car company, and a patent fight."],
                      fade(t, 3.0, self.T_MAP, 0.5, 0.4), size=34)
            return c.frame()
        u = ease((t - self.T_MAP) / 8.0)
        view = (-96 + (-80.6 + 96) * u, 52 + (43.9 - 52) * u, 6500 + (1150 - 6500) * u)
        if t > 45.0:
            # out a little to take in Detroit
            v2 = ease((t - 45.0) / 4.0)
            view = (view[0] + (-81.6 - view[0]) * v2, view[1] + (43.0 - view[1]) * v2, view[2] + (1700 - view[2]) * v2)
        im, to = CM.draw(view, a_ca=0.9, a_us=0.7)
        c = Canvas(np.asarray(im))
        for (tk, lon, lat, label, sub, dx, dy) in CANADA4["pins"]:
            pa = a * smooth((t - tk) / 0.5)
            if pa <= 0:
                continue
            x, y = to(lon, lat)
            c.circle((x, y), 11, (255, 222, 140), pa)
            anchor = "la" if dx >= 0 else "ra"
            c.line([(x, y), (x + dx * 0.8, y + dy * 0.8)], (255, 222, 140), pa, 2)
            c.label((x + dx, y + dy - 18), label, pa, 30, L.INK, anchor=anchor, weight="SemiBold", box=True)
            if sub:
                c.text((x + dx, y + dy + 28), sub, 22, L.INK, pa, "Regular", anchor=anchor)
        cards = CANADA4["cards"]
        for k, (tk, head, body) in enumerate(cards):
            uu = fade(t, tk, (cards[k + 1][0] if k + 1 < len(cards) else self.dur) - 0.2, 0.5, 0.4) * a
            if uu <= 0:
                continue
            c.rect((80, 40, 1840, 110 + 50 + 44 * len(body)), (10, 11, 13), 0.88 * uu, r=18)
            c.text((120, 74), head, 40, L.INK, uu, "SemiBold")
            yy = 140
            for line in body:
                c.text((120, yy), line, 29, L.INK_SOFT, uu, "Regular")
                yy += 44
        return c.frame()


SECTIONS["canada4"] = Canada4


# ================================================================== the verdict
class Verdict4(F2.Verdict2):
    name, dur = "verdict4", 30.0

    def rows(self):
        ft = F2.force_table()

        def race(d):
            js = run_or_none(f"race4_{d}")
            if js is None or js["outcome"] == "held":
                return None
            return js["T_fail"], js["outcome"]

        def worn(d):
            return climb(f"oil_used10_{d}")

        def race_txt(d, held="Held to the end of the race (15 N·m)."):
            r = race(d)
            if r is None:
                return held
            return f"{'Popped out' if r[1] == 'cam-out' else 'Stripped'} at {r[0]:.1f} N·m in the race."

        wt = worn("torx")
        torx_w = "even with a worn-out bit" if wt is None else "until the bit was worn out"
        side = F2.res("side_light_oil_slotted")["F_slip"]
        return [
            ("torx", "Best overall", f"{race_txt('torx')} Straight walls: it never climbed out, {torx_w}."),
            ("square", "Best when straight, and Canada's pick", f"{race_txt('square')} Squashes the least steel; beats Phillips."),
            ("pozidriv", "Phillips, fixed, but keep it straight", "First out of the race, held 6° off. Straight, its upright flanks never let it climb."),
            ("hex", "Strong, but pushes out", f"{race_txt('hex')} At 5 N·m its corners push outward with {ft['hex']['outward_N'] / 9.81:.0f} kg of force."),
            ("slotted", "Fine pushed hard; slips sideways", f"{race_txt('slotted')} A {side / 9.81:.1f} kg sideways nudge slid it out."),
            ("phillips", "The easiest to pop out", f"{race_txt('phillips')} Its walls lean 4°: add wax, a wobble or a worn bit, and out it comes."),
        ]

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 1.2)
        c.text((W / 2, 110), "So which screw head is best?", 54, L.INK, a, "SemiBold", anchor="mm")
        y = 200
        for k, (d, head, line) in enumerate(self.rows()):
            ak = a * smooth((t - 1.5 - k * 2.0) / 0.6)
            c.text((180, y), V.NAMES[d], 40, L.DRIVE_COL[d], ak, "SemiBold")
            c.text((470, y + 2), head, 34, L.INK, ak, "SemiBold")
            c.text((470, y + 48), line, 26, L.INK_SOFT, ak, "Regular")
            y += 108
        if t > 16.5:
            c.caption(["Whatever the head: the right size bit, a firm straight push,",
                       "and a fresh bit. They're cheap; your screws aren't."], fade(t, 16.5, self.dur, 0.6, 1.0), size=38)
        return c.frame()

    def cues(self):
        return [(1.5 + k * 2.0, "tick", {"vel": 0.6}) for k in range(6)] + [(16.6, "ding", {"vel": 0.7})]


SECTIONS["verdict4"] = Verdict4


if __name__ == "__main__":
    s = SECTIONS[sys.argv[1]]()
    if len(sys.argv) > 2:
        for x in sys.argv[2:]:
            s.render(still=float(x))
    else:
        s.render()