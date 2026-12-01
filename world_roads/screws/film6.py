"""Cam-out, sixth cut: a mystery. Two screws, one store, a border. At Home Depot, Canada buys the square
(Robertson) screwdriver; the US hardly does. Why? Each suspect (performance, durability, cost, ease of
making) is tested and ruled out, until history answers it; then: if Torx works best, why isn't it the leader?

Captions carry the story with the sound off; engineering detail sits in small side panels and source lines,
for the sceptic watching on a phone.

    python film6.py NAME [still times...]
"""
import os, sys, math, json, functools
import numpy as np
import cv2
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import look as L
from look import W, H, FPS, smooth, ease, fade, Canvas
import views as V
import film as F1
import film2 as F2
import film4 as F4
import film5 as F5

ORDER = F2.ORDER
CA_RED, US_BLUE = F5.CA_RED, F5.US_BLUE
SUSPECTS = ["Performance", "Durability", "Cost", "Ease of making"]
DATA = os.path.join(HERE, "data6.json")          # the sourced numbers for the market, price and durability cards


def data():
    return json.load(open(DATA)) if os.path.exists(DATA) else {}


class Section(L.Section):
    pass


SECTIONS = {}


# ================================================================== shared pieces
def source(c, s, a, y=1052, x=W - 40, anchor="rm"):
    """a small source line, bottom right: for the viewer who pauses to check"""
    if a > 0 and s:
        c.text((x, y), s, 21, L.INK_SOFT, a * 0.9, "Regular", anchor=anchor)


def big(c, lines, a, y=900, size=60, col=L.INK):
    """the story line: big, centred, low, on the caption band (readable on a phone with the sound off)"""
    if a <= 0:
        return
    if isinstance(lines, str):
        lines = [lines]
    c.caption([""] * len(lines), a, y=y + 30, size=size)
    h = size * 1.22
    y0 = y - (len(lines) - 1) * h
    for k, s in enumerate(lines):
        c.text((W / 2, y0 + k * h), s, size, col, a, "Display", anchor="mm")


def chips(c, now, ruled, a, y=930, size=34, names=SUSPECTS, cx=W / 2, now_col=L.TWIST):
    """the suspects as a row of chips: ruled out (struck, red cross), the one on trial (orange), the rest (dim)"""
    if a <= 0:
        return
    pad, gap = 30, 26
    ws = [c.width(s, size, "SemiBold") + 2 * pad for s in names]
    x = cx - (sum(ws) + gap * (len(ws) - 1)) / 2
    for k, (s, w) in enumerate(zip(names, ws)):
        box = (x, y - size, x + w, y + size)
        if k in ruled:
            c.rect(box, (46, 30, 30), 0.95 * a, r=size, outline=(120, 64, 64), width=2)
            c.text((x + w / 2, y), s, size, (176, 160, 160), a, "SemiBold", anchor="mm")
            c.line([(x + pad - 8, y + 2), (x + w - pad + 8, y + 2)], L.FAIL, a, 5)
        elif k == now:
            c.rect(box, tuple(int(v * 0.25) for v in now_col), 0.92 * a, r=size, outline=now_col, width=4)
            c.text((x + w / 2, y), s, size, now_col, a, "SemiBold", anchor="mm")
        else:
            c.rect(box, (36, 39, 46), 0.96 * a, r=size, outline=(150, 154, 162), width=3)
            c.text((x + w / 2, y), s, size, L.INK, a, "SemiBold", anchor="mm")
        x += w + gap


def stamp(c, s, center, a, angle=-8.0, size=96, col=L.FAIL, scale=1.0):
    """a rubber stamp: bold letters in a rounded border, rotated, slammed down (scale > 1 on the way in)"""
    if a <= 0:
        return
    f = L.font(int(size * scale), "Display")
    tw = f.getlength(s)
    pad = int(0.34 * size * scale)
    iw, ih = int(tw + 2 * pad), int(size * scale * 1.5)
    im = Image.new("RGBA", (iw + 20, ih + 20), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    rgba = L.rgba(col, a)
    d.rounded_rectangle((10, 10, 10 + iw, 10 + ih), int(0.16 * size * scale), outline=rgba, width=max(4, int(size * scale / 12)))
    d.text((10 + iw / 2, 10 + ih / 2), s, font=f, fill=rgba, anchor="mm")
    # a worn-ink look: knock a few speckles out of the letters
    arr = np.array(im)
    rng = np.random.default_rng(7)
    m = rng.random(arr.shape[:2]) < 0.06
    arr[m, 3] = (arr[m, 3] * 0.35).astype(np.uint8)
    im = Image.fromarray(arr).rotate(angle, resample=Image.BICUBIC, expand=True)
    c.layer.alpha_composite(im, (int(center[0] - im.width / 2), int(center[1] - im.height / 2)))


def outline(c, pts, col, a, width=8, ss=3):
    """a closed, anti-aliased outline through pts (frame pixels): drawn 3x larger and scaled down"""
    if a <= 0 or len(pts) < 3:
        return
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = width * 2
    x0, y0 = int(min(xs) - pad), int(min(ys) - pad)
    x1, y1 = int(max(xs) + pad), int(max(ys) + pad)
    im = Image.new("RGBA", ((x1 - x0) * ss, (y1 - y0) * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    q = [((x - x0) * ss, (y - y0) * ss) for x, y in pts]
    d.line(q + q[:2], fill=L.rgba(col, a), width=int(width * ss), joint="curve")
    im = im.resize((x1 - x0, y1 - y0), Image.LANCZOS)
    c.layer.alpha_composite(im, (x0, y0))


def slam(t, t0):
    """the stamp's scale and alpha as it lands at t0"""
    u = (t - t0) / 0.18
    if u < 0:
        return 0.0, 1.0
    return min(1.0, u * 1.5), 1.0 + 0.5 * max(0.0, 1.0 - u)


def blurred(fr, k=12, dark=0.55):
    return L.blackout(cv2.GaussianBlur(fr, (0, 0), k), dark)


def bg_still(name, t=0.0, dur=1.0, z0=1.0, z1=1.04, blur=12, dark=0.55):
    img = F2.still(name)
    if img is None:
        return np.full((H, W, 3), L.BG, np.uint8)
    fr = F2.kenburns(img, t, dur, z0, z1)[0]
    return blurred(fr, blur, dark) if blur else fr


def bg_plate(shot, t, n, blur=12, dark=0.55, every=2):
    fr = F2.blended(shot, t, n, every=every)[0]
    return blurred(fr, blur, dark) if blur else fr


def flash(c, u, k=0.4):
    """a white flash on a hard cut"""
    if u >= 0.1:
        return
    c.flush()
    arr = np.asarray(c.base).astype(np.float32)
    arr[..., :3] = arr[..., :3] + (255 - arr[..., :3]) * (k * (1 - u / 0.1))
    c.base = Image.fromarray(arr.astype(np.uint8), "RGBA")


# ================================================================== the open: two screws, one store, one border
GLOBE = "The Globe and Mail, 15 June 2002, quoting Home Depot's sales figures"


class Open6(Section):
    """a Phillips and a Robertson screw side by side: in Canada one outsells every other screwdriver; across the
    border the other takes over. Which is which? Then the two numbers, each with its source."""
    name, dur = "open6", 34.0
    T_B2, T_B3 = 4.2, 9.9                       # the claim gets 5.7 s: long enough to read twice
    T_ASK, T_REVEAL, T_PAIRS, T_BARS = 13.9, 15.5, 18.5, 24.0

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.25, 0.6)
        if self.T_PAIRS <= t < self.T_BARS:
            return self.pairs(t - self.T_PAIRS, a)
        if t < self.T_PAIRS:
            img = F2.still("pair")
            pm = F2.still_meta("pair")
            if img is None:
                fr, crop = np.full((H, W, 3), L.BG, np.uint8), None
            else:
                fr, crop = F2.kenburns(img, t, self.T_PAIRS, 1.0, 1.14, (0.5, 0.54), (0.5, 0.53))
            c = Canvas(L.vignette(fr, 0.35))
            if t < self.T_B2:
                big(c, ["Two screws.", "Both sold at Home Depot."], fade(t, 0.4, self.T_B2, 0.3, 0.3), y=930, size=62)
            elif t < self.T_B3:
                big(c, ["In Canada, the screwdriver that fits one of them", "outsells every other kind, combined."],
                    fade(t, self.T_B2, self.T_B3, 0.3, 0.3), y=930, size=58)
            elif t < self.T_ASK:
                big(c, ["Cross the border,", "and the other one takes over."], fade(t, self.T_B3, self.T_ASK, 0.3, 0.3), y=930, size=60)
            else:
                ua = fade(t, self.T_ASK, self.T_PAIRS, 0.25, 0.3)
                c.text((W / 2, 140), "Which is which?", 110, L.INK, ua * (1 - smooth((t - self.T_REVEAL - 0.3) / 0.3)),
                       "Display", anchor="mm")
                if crop is not None and t > self.T_REVEAL:
                    src = (img.shape[1], img.shape[0])
                    for k, (d, tag, col) in enumerate((("square", "CANADA", CA_RED), ("phillips", "USA", US_BLUE))):
                        ur = smooth((t - self.T_REVEAL - 0.5 * k) / 0.3) * ua
                        if ur <= 0:
                            continue
                        # the head's own outline (its rim through the camera), settling onto the head as it appears
                        pts = [F2.to_frame(q, crop, src) for q in pm[d + "_rimpts"]]
                        cx_ = sum(p[0] for p in pts) / len(pts)
                        cy_ = sum(p[1] for p in pts) / len(pts)
                        sc_ = 1.0 + 0.18 * (1 - ur)
                        pts = [(cx_ + (x - cx_) * sc_, cy_ + (y - cy_) * sc_) for x, y in pts]
                        outline(c, pts, col, ur, width=8)
                        c.label((cx_, min(p[1] for p in pts) - 26), tag, ur, 64, col, anchor="md", weight="Bold", box=True)
                    big(c, ["The square Robertson is Canada's.", "The Phillips cross is America's."],
                        fade(t, self.T_REVEAL + 0.9, self.T_PAIRS, 0.3, 0.3), y=930, size=56)
            return c.frame()
        # the two numbers, each with its own source
        import canada as CM
        u = t - self.T_BARS
        im, to = CM.draw((-95, 49, 5600), a_ca=0.55, a_us=0.45)
        fr = cv2.GaussianBlur(np.asarray(im), (0, 0), 6)
        c = Canvas(L.blackout(fr, 0.62))
        ua = smooth(u / 0.25) * a
        sh = data().get("shelf_2026", {})
        us_ph = 100.0 * sh["us"]["phillips"] / sh["us"]["total"] if sh else 47.4
        ca_ph = 100.0 * sh["ca"]["phillips"] / sh["ca"]["total"] if sh else 4.5
        rows = [("Robertson screwdrivers", "share of Home Depot's screwdriver sales", L.DRIVE_COL["square"],
                 [("CANADA", 55.0, CA_RED, "55%"), ("USA", 5.0, US_BLUE, "under 5%")],
                 "11× the share in Canada", GLOBE),
                ("Phillips wood screws", "share of the wood screws on Home Depot's website", L.DRIVE_COL["phillips"],
                 [("USA", us_ph, US_BLUE, f"{us_ph:.0f}%"), ("CANADA", ca_ph, CA_RED, f"{ca_ph:.1f}%")],
                 f"{us_ph / ca_ph:.0f}× the share in the US",
                 "homedepot.com and homedepot.ca, Wood Screws by drive style, 1 Dec 2026 (products listed, not units sold)")]
        x0, x1 = 360, 1080
        c.text((W / 2, 70), "Count the screwdrivers, or count the screws: same story", 46, L.INK, ua, "Display", anchor="mm")
        for k, (head, sub, hcol, bars, ratio, src) in enumerate(rows):
            uk = ua * smooth((u - 2.6 * k) / 0.3)
            if uk <= 0:
                continue
            yb = 170 + k * 440
            c.text((120, yb), head, 54, hcol, uk, "Display")
            c.text((120 + c.width(head, 54, "Display") + 24, yb + 34), sub, 28, L.INK_SOFT, uk, "Regular", anchor="ls")
            for j, (lab, pct, col, shown) in enumerate(bars):
                y = yb + 110 + j * 104
                g = ease((u - 2.6 * k - 0.2 - 0.3 * j) / 0.8)
                c.text((x0 - 30, y + 36), lab, 46, L.INK, uk, "Display", anchor="rm")
                c.rect((x0, y, x1, y + 72), (40, 42, 46), 0.8 * uk, r=10)
                wb = max(12, (x1 - x0) * pct / 100.0 * g)
                c.rect((x0, y, x0 + wb, y + 72), col, uk, r=10)
                c.text((x0 + wb + 20, y + 36), shown, 48, col, uk * smooth((u - 2.6 * k - 0.9) / 0.3), "Display", anchor="lm")
            c.text((1500, yb + 214), ratio, 60, L.TWIST, uk * smooth((u - 2.6 * k - 1.3) / 0.2), "Display", anchor="mm")
            source(c, src, uk, y=yb + 352, x=120, anchor="lm")
        flash(c, u)
        return c.frame()

    # ---- every screw needs its matching driver: the real heads, beside the driver tips that fit them
    @staticmethod
    @functools.lru_cache(None)
    def head_icon(d, size=220):
        img = F2.still("pair")
        pm = F2.still_meta("pair")
        h0, w0 = img.shape[:2]
        xs = [q[0] * w0 for q in pm[d + "_rimpts"]]
        ys = [q[1] * h0 for q in pm[d + "_rimpts"]]
        m = 0.07 * (max(xs) - min(xs))
        crop = img[int(min(ys) - m):int(max(ys) + m), int(min(xs) - m):int(max(xs) + m)]
        # seen from 35 degrees up, the head is an ellipse: stretch it back to a circle, as if from above
        ic = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LANCZOS4)
        yy, xx = np.mgrid[0:size, 0:size]
        r = np.hypot(xx - size / 2 + 0.5, yy - size / 2 + 0.5) / (size / 2)
        alpha = np.clip((1.0 - r) * size / 3.0, 0, 1)
        return np.dstack([ic, (alpha * 255).astype(np.uint8)])

    @staticmethod
    @functools.lru_cache(None)
    def tip_icon(d, size=220, ss=3):
        """a driver's tip, end on: the 1/4-inch hex shank, and the tip that fits the recess"""
        S = size * ss
        im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        cx = cy = S / 2
        dr.ellipse((0, 0, S - 1, S - 1), fill=(34, 36, 40, 255), outline=(70, 74, 80, 255), width=3 * ss)
        hexr = 0.40 * S
        dr.polygon([(cx + hexr * math.cos(math.radians(30 + 60 * k)), cy + hexr * math.sin(math.radians(30 + 60 * k)))
                    for k in range(6)], fill=(104, 108, 114, 255))
        tip = (196, 200, 206, 255)
        if d == "square":
            a0, rs = math.radians(0.0), 0.21 * S          # a diamond, turned like the recess beside it
            dr.polygon([(cx + rs * math.cos(a0 + k * math.pi / 2), cy + rs * math.sin(a0 + k * math.pi / 2)) for k in range(4)],
                       fill=tip)
        else:
            a0, L1, w1 = math.radians(-18.0), 0.30 * S, 0.065 * S
            for k in range(2):
                ang = a0 + k * math.pi / 2
                ux, uy = math.cos(ang), math.sin(ang)
                vx, vy = -uy, ux
                dr.polygon([(cx - L1 * ux - w1 * vx, cy - L1 * uy - w1 * vy), (cx + L1 * ux - w1 * vx, cy + L1 * uy - w1 * vy),
                            (cx + L1 * ux + w1 * vx, cy + L1 * uy + w1 * vy), (cx - L1 * ux + w1 * vx, cy - L1 * uy + w1 * vy)],
                           fill=tip)
            dr.ellipse((cx - 0.09 * S, cy - 0.09 * S, cx + 0.09 * S, cy + 0.09 * S), fill=tip)
        return np.asarray(im.resize((size, size), Image.LANCZOS))

    def pairs(self, u, a):
        img = F2.still("pair")
        fr = F2.kenburns(img, self.T_PAIRS, self.T_PAIRS, 1.0, 1.14, (0.5, 0.54), (0.5, 0.53))[0] if img is not None \
            else np.full((H, W, 3), L.BG, np.uint8)
        c = Canvas(blurred(fr, 16, 0.72))
        ua = a * smooth(u / 0.3)
        c.text((W / 2, 140), "Every screw needs its matching screwdriver", 64, L.INK, ua, "Display", anchor="mm")
        for k, (d, name, col) in enumerate((("square", "Robertson", L.DRIVE_COL["square"]),
                                            ("phillips", "Phillips", L.DRIVE_COL["phillips"]))):
            y = 335 + k * 275
            uk = ua * smooth((u - 0.4 - 0.6 * k) / 0.4)
            if uk <= 0:
                continue
            for x, icon, lab in ((620, self.head_icon(d), f"{name} screw"), (1300, self.tip_icon(d), f"{name} driver")):
                ic = Image.fromarray(icon)
                if uk < 1:
                    al = np.asarray(ic).copy()
                    al[..., 3] = (al[..., 3] * uk).astype(np.uint8)
                    ic = Image.fromarray(al)
                c.layer.alpha_composite(ic, (int(x - ic.width / 2), int(y - ic.height / 2)))
                c.text((x, y + 136), lab, 34, col, uk, "SemiBold", anchor="mm")
            ua2 = uk * smooth((u - 0.9 - 0.6 * k) / 0.3)
            c.arrow((850, y), (1080, y), L.HOLD, ua2, width=8, head=22)
            c.arrow((1080, y), (850, y), L.HOLD, ua2, width=8, head=22)
            c.text((965, y - 40), "fits", 34, L.HOLD, ua2, "SemiBold", anchor="mm")
        big(c, ["A square screw needs a square driver. So the screws a country", "buys and the screwdrivers it buys tell the same story."],
            a * smooth((u - 1.6) / 0.4), size=46, y=960)
        return c.frame()

    def cues(self):
        return [(0.0, "ding", {"vel": 0.6}), (self.T_B2, "tick", {"vel": 0.7}), (self.T_B3, "tick", {"vel": 0.7}),
                (self.T_PAIRS - 0.15, "whoosh", {"dur": 0.35, "vel": 0.6}), (self.T_PAIRS + 0.9, "pop", {"vel": 0.7}),
                (self.T_PAIRS + 1.5, "pop", {"vel": 0.7}),
                (self.T_ASK, "whoosh", {"dur": 0.35, "vel": 0.6}), (self.T_REVEAL, "pop", {"vel": 1.0}),
                (self.T_REVEAL + 0.5, "pop", {"vel": 0.9}),
                (self.T_BARS - 0.15, "whoosh", {"dur": 0.35, "vel": 0.7}), (self.T_BARS + 1.3, "ding", {"vel": 0.9}),
                (self.T_BARS + 3.9, "ding", {"vel": 0.9})]


SECTIONS["open6"] = Open6


# ================================================================== the other four
class Others6(F2.Lineup2):
    """the six side by side: these two aren't the only screws"""
    name, dur = "others6", 12.0

    def frame(self, t):
        tt = t * 14.0 / self.dur
        fr, i0, i1, w = F2.blended("lineup2", tt, 14 * FPS)
        m0, m1, w = F2.lerp_meta("lineup2", i0, i1, w)
        c = Canvas(L.vignette(fr, 0.25))
        if m0:
            for k, d in enumerate(ORDER):
                h0 = m0["drives"][d]["head"]
                h1 = m1.get("drives", m0["drives"])[d]["head"]
                x = (h0[0] + (h1[0] - h0[0]) * w) * W
                y = min((h0[1] + (h1[1] - h0[1]) * w) * H + 64, 760)
                ak = fade(t, 0.8 + 0.3 * k, self.dur, 0.5, 0.5) * (0.0 if x < 40 or x > W - 40 else 1.0)
                c.label((x, y), V.NAMES[d], ak, 38, L.DRIVE_COL[d], anchor="ma", weight="SemiBold", box=True)
        if t < 5.5:
            big(c, ["But those two aren't the only screws."], fade(t, 0.3, 5.5, 0.3, 0.3), size=62)
        else:
            big(c, ["Slotted, Pozidriv, hex and Torx each take a share,", "and the split changes at the border."],
                fade(t, 5.5, self.dur, 0.3, 0.5), size=54)
        return c.frame()


SECTIONS["others6"] = Others6


# ================================================================== the shelf, drive by drive
SHELF_ORDER = ["phillips", "torx", "square", "hex", "slotted"]
SHELF_SRC = "homedepot.com and homedepot.ca, Wood Screws, by the sites' drive-style filter, 1 Dec 2026: products listed, not units sold"


def shelf_bar(c, x0, x1, y, h, counts, total, a, g=1.0, min_lab=0.16):
    """a 100% bar split by drive type: big parts labelled inside, small ones (3% and up) underneath"""
    x = x0
    below = []
    for d in SHELF_ORDER:
        n = counts.get(d, 0)
        if not n:
            continue
        f = n / total
        w = (x1 - x0) * f * g
        c.rect((x, y, x + max(w - 3, 1), y + h), L.DRIVE_COL[d], a, r=6)
        name = V.NAMES[d] if d != "torx" else "Torx / star"
        if f >= min_lab and g > 0.95:
            c.text((x + w / 2, y + h / 2 - 18), name, 32, (20, 20, 22), a, "Bold", anchor="mm")
            c.text((x + w / 2, y + h / 2 + 22), f"{100 * f:.0f}%", 38, (20, 20, 22), a, "Display", anchor="mm")
        elif f >= 0.015 and g > 0.95:
            below.append((x + w / 2, d, name, f))
        x += w
    rx = x1 + 1e9
    for cx, d, name, f in sorted(below, key=lambda b: -b[0]):     # right to left, kept inside the bar's span
        s = f"{name} {100 * f:.0f}%" if f >= 0.095 else f"{name} {100 * f:.1f}%"
        wdt = c.width(s, 28, "SemiBold")
        tx = min(cx, rx - wdt / 2 - 24, x1 - wdt / 2)
        c.line([(cx, y + h + 4), (tx, y + h + 22)], L.DRIVE_COL[d], a, 2)
        c.text((tx, y + h + 26), s, 28, L.DRIVE_COL[d], a, "SemiBold", anchor="ma")
        rx = tx - wdt / 2
    rest = total - sum(counts.get(d, 0) for d in SHELF_ORDER)
    return rest


class Shelf6(Section):
    """Home Depot's wood-screw shelf in each country, split by drive"""
    name, dur = "shelf6", 15.5

    def frame(self, t):
        import canada as CM
        im, to = CM.draw((-95, 49, 5600), a_ca=0.5, a_us=0.4)
        c = Canvas(L.blackout(cv2.GaussianBlur(np.asarray(im), (0, 0), 8), 0.68))
        a = fade(t, 0.0, self.dur, 0.4, 0.6)
        sh = data()["shelf_2026"]
        c.text((W / 2, 110), "Every wood screw on Home Depot's website, by drive", 56, L.INK, a, "Display", anchor="mm")
        x0, x1 = 330, 1800
        for k, (key, lab, col) in enumerate((("us", "USA", US_BLUE), ("ca", "CANADA", CA_RED))):
            y = 300 + k * 260
            uk = a * smooth((t - 0.5 - 1.2 * k) / 0.3)
            g = ease((t - 0.6 - 1.2 * k) / 1.0)
            c.text((x0 - 30, y + 70), lab, 54, col, uk, "Display", anchor="rm")
            shelf_bar(c, x0, x1, y, 140, sh[key], sh[key]["total"], uk, g)
            c.text((x0 - 30, y + 122), f"{sh[key]['total']} products", 24, L.INK_SOFT, uk, "Regular", anchor="ra")
        # the small ones, named below
        small = "Slotted: 2 of 861 in the US, none in Canada. Pozidriv barely appears on either site."
        c.text((W / 2, 790), small, 30, L.INK_SOFT, a * smooth((t - 3.0) / 0.4), "Regular", anchor="mm")
        if t < 8.8:
            big(c, ["Canada: 82% square. The US: Phillips,", "with Torx close behind."], fade(t, 3.2, 8.8, 0.3, 0.3), size=52, y=940)
        else:
            big(c, ["Same store. Same screws on offer.", "Completely different shelves."], fade(t, 8.8, self.dur, 0.3, 0.5), size=52, y=940)
        source(c, SHELF_SRC, a)
        return c.frame()

    def cues(self):
        return [(0.6, "whoosh", {"dur": 0.5, "vel": 0.5}), (1.8, "whoosh", {"dur": 0.5, "vel": 0.5}), (3.2, "ding", {"vel": 0.6})]


SECTIONS["shelf6"] = Shelf6

# ================================================================== the question, and the suspects
class Mystery6(Section):
    name, dur = "mystery6", 10.0

    def frame(self, t):
        import canada as CM
        im, to = CM.draw((-95, 49, 5600 - 600 * ease(t / self.dur)), a_ca=0.7, a_us=0.55)
        c = Canvas(L.blackout(np.asarray(im), 0.35))
        a = fade(t, 0.0, self.dur, 0.3, 0.6)
        u1 = a * (1 - smooth((t - 4.4) / 0.4))
        c.text((W / 2, 400), "Why?", 220, L.INK, u1 * smooth(t / 0.2), "Display", anchor="mm")
        c.text((W / 2, 600), "What could split one hardware aisle in two?", 56, L.INK, u1 * smooth((t - 1.2) / 0.3),
               "SemiBold", anchor="mm")
        u2 = a * smooth((t - 4.6) / 0.4)
        c.text((W / 2, 330), "The suspects", 100, L.INK, u2, "Display", anchor="mm")
        n = sum(1 for k in range(4) if t > 5.2 + 0.55 * k)
        names = SUSPECTS[:n] + [""] * 0
        if n:
            chips(c, -1, (), u2, y=560, size=44, names=names)
        c.text((W / 2, 760), "… or something else entirely?", 50, L.INK_SOFT, a * smooth((t - 7.6) / 0.4), "Medium", anchor="mm")
        return c.frame()

    def cues(self):
        return [(0.0, "ding", {"vel": 0.8})] + [(5.2 + 0.55 * k, "tick", {"vel": 0.9}) for k in range(4)] + \
               [(7.6, "boing", {"vel": 0.5})]


SECTIONS["mystery6"] = Mystery6


# ================================================================== a suspect's card, and its verdict
class Ask(Section):
    """SUSPECT #k: the question, and the line-up of suspects with this one lit"""
    dur = 4.6

    def frame(self, t):
        c = Canvas(self.bg(t))
        a = fade(t, 0.0, self.dur, 0.25, 0.5)
        if self.k is not None and self.k < len(SUSPECTS):
            c.text((W / 2, 300), f"SUSPECT #{self.k + 1}", 34, L.TWIST, a, "SemiBold", anchor="mm", spacing=8)
        c.text((W / 2, 450), self.question, 120, L.INK, a * smooth(t / 0.2), "Display", anchor="mm")
        c.text((W / 2, 580), self.sub, 48, L.INK_SOFT, a * smooth((t - 0.5) / 0.3), "Medium", anchor="mm")
        if self.k is not None:
            chips(c, self.k, set(range(min(self.k, len(SUSPECTS)))), a, y=880, size=36)
        return c.frame()

    def cues(self):
        return [(0.0, "whoosh", {"dur": 0.4, "vel": 0.7}), (0.25, "ding", {"vel": 0.7})]


class Ruled(Section):
    """the verdict on a suspect: the evidence in one line, and the stamp"""
    dur = 5.4
    stamp_text, col, title, solved = "RULED OUT", L.FAIL, None, False

    def frame(self, t):
        c = Canvas(self.bg(t))
        a = fade(t, 0.0, self.dur, 0.3, 0.5)
        title = self.title or (SUSPECTS[self.k] if self.k < len(SUSPECTS) else "")
        c.text((W / 2, 200), title, 100, L.INK, a, "Display", anchor="mm")
        for j, s in enumerate(self.lines):
            c.text((W / 2, 330 + 66 * j), s, 46, L.INK, a * smooth((t - 0.3 - 0.3 * j) / 0.3), "Medium", anchor="mm")
        sa, sc = slam(t, 1.9)
        stamp(c, self.stamp_text, (W / 2, 640), a * sa, scale=sc, col=self.col, size=120)
        if self.solved:
            chips(c, 4, set(range(4)), a, y=930, size=34, names=SUSPECTS + ["History"], now_col=L.HOLD)
        else:
            chips(c, -1, set(range(self.k + 1)) if t > 2.0 else set(range(self.k)), a, y=930, size=34)
        return c.frame()

    def cues(self):
        return [(1.9, "clack", {"vel": 1.2}), (1.95, "pop", {"vel": 0.6})]


def bg_race(t):
    return bg_plate("race4", 26.0, 870)


def bg_worn(t):
    return bg_still("worn", t, 5.0)


def bg_punch(t):
    return bg_still("punches", t, 5.0)


def bg_pair(t):
    return bg_still("pair", t, 5.0)


def bg_map(t):
    import canada as CM
    im, to = CM.draw((-95, 49, 5600), a_ca=0.7, a_us=0.55)
    return L.blackout(cv2.GaussianBlur(np.asarray(im), (0, 0), 8), 0.55)


def bg_torx(t):
    return bg_plate("winner2", 5.0, 180)


def ask(name, k, question, sub, bg):
    SECTIONS[name] = type(name, (Ask,), dict(name=name, k=k, question=question, sub=sub, bg=staticmethod(bg)))


def ruled(name, k, lines, bg, **kw):
    SECTIONS[name] = type(name, (Ruled,), dict(name=name, k=k, lines=lines, bg=staticmethod(bg), **kw))


ask("ask_perf", 0, "Is it performance?", "Maybe one simply works better.", bg_race)
ask("ask_dur", 1, "Is it durability?", "Maybe one wears out slower.", bg_worn)
ask("ask_cost", 2, "Is it cost?", "Maybe one is cheaper.", bg_pair)
ask("ask_make", 3, "Is it ease of making?", "Maybe one is easier to manufacture.", bg_punch)
ask("ask_hist", 4, "So what was it?", "A man, a car company, and a patent.", bg_map)
ask("ask_torx", None, "So why isn't Torx #1?", "It won every test we threw at it.", bg_torx)


# ================================================================== suspect 1: performance
CHEW = (255, 150, 50)          # a bit turning into the head: the recess is being chewed
CHEW_TURN = 0.10              # rad (about 6°): far past the clearance and the elastic give, so the steel is flowing


@functools.lru_cache(None)
def race_series(d):
    """the run's twist in the screw (N m), its running peak, and the bit's turn (rad), against simulated time"""
    js, z = V.run(f"race4_{d}")
    T = np.maximum(z["T"], 0.0) / 1000.0
    return z["t"], T, np.maximum.accumulate(T), z["turn"]


class Race6(F4.Race4):
    """the race, with the engineering in a side panel, and a bar for the twist in each screw: the ranking is by
    the most twist each took, which isn't the order they gave out (Robertson and hex hang on longer by chewing
    their heads, so the twist in them climbs slowly and tops out below slotted's)"""
    name = "race6"
    METER_LABEL = "THE DRILL WINDS UP TO"
    BAR_IN = 1.6                  # the bars come in as the drill starts to wind
    TFULL = 15.0

    def first_fail(self):
        fs = [self.fail_time(d) for d in ORDER if self.fail_time(d) is not None]
        return min(fs) if fs else self.dur

    def film_t(self, ts):
        return (60 + (ts - 0.042) / F2.RACE_SIM_SPAN() * 720) / FPS

    def chewing(self, d, ts):
        """the bit has turned well into the head and the screw is still in, for long enough to read"""
        js = F2.res(f"race4_{d}")
        t, T, Tpk, turn = race_series(d)
        if float(np.interp(ts, t, turn)) < CHEW_TURN:
            return False
        if js["outcome"] == "held":
            return True
        if ts >= js["t_fail"]:
            return False
        k = int(np.argmax(turn >= CHEW_TURN))
        return self.film_t(js["t_fail"]) - self.film_t(t[k]) > 0.6

    def holding(self, c, d, x, y, Tn, ts, a):
        if self.chewing(d, ts):
            c.text((x, y + 58), "CHEWING THE HEAD", 22, CHEW, a, "Bold", anchor="ma", spacing=1)
            c.text((x, y + 90), f"holding {Tn:.1f} N·m", 24, CHEW, a * 0.9, "Medium", anchor="ma")
        else:
            super().holding(c, d, x, y, Tn, ts, a)

    def places(self):
        """1st to 6th by the most twist each took (the held one first)"""
        r = []
        for d in ORDER:
            js = F2.res(f"race4_{d}")
            r.append((99.0 if js["outcome"] == "held" else js["T_fail"], d))
        return {d: k + 1 for k, (_, d) in enumerate(sorted(r, reverse=True))}

    def results(self, c, t, ts, out, a):
        """a bar for each screw, in the order they stand: the twist in it now, a mark at the most it has taken;
        when it gives way the bar stops at that mark and turns red. At the end, their places."""
        ub = a * smooth((t - self.BAR_IN) / 0.5)
        if ub <= 0:
            return
        x0, y0, x1 = W - 640, 160, W - 50
        rh = 40
        y1 = y0 + 64 + rh * len(ORDER) + 30
        c.rect((x0, y0, x1, y1), (10, 11, 13), 0.8 * ub, r=14)
        c.text((x0 + 26, y0 + 22), "THE TWIST IN EACH SCREW, N·m", 20, L.INK_SOFT, ub, "SemiBold", spacing=2)
        last = max(self.fail_time(d) or 0.0 for d in ORDER)
        up = ub * smooth((t - last - 0.8) / 0.5)
        pl = self.places()
        bx0, bx1 = x0 + 196, x1 - 86
        for k in (5, 10, 15):
            gx = bx0 + (bx1 - bx0) * k / self.TFULL
            c.line([(gx, y0 + 58), (gx, y1 - 34)], L.GRID, ub, 1)
            c.text((gx, y1 - 28), f"{k}", 18, L.INK_SOFT, ub, "Medium", anchor="ma")
        for i, d in enumerate(ORDER):
            js = F2.res(f"race4_{d}")
            tt, T, Tpk, turn = race_series(d)
            failed = js["outcome"] != "held" and ts >= js["t_fail"]
            if failed:
                Tn = pk = js["T_fail"]
                col = L.FAIL
            else:
                Tn = float(np.interp(ts, tt, T))
                pk = float(np.interp(ts, tt, Tpk))
                col = CHEW if self.chewing(d, ts) else L.DRIVE_COL[d]
            yc = y0 + 64 + rh * i + rh / 2 - 4
            if up > 0:
                c.text((x0 + 26, yc), f"{pl[d]}", 24, L.INK, up, "Display", anchor="lm")
            c.text((x0 + 60, yc), V.NAMES[d], 24, L.FAIL if failed else L.DRIVE_COL[d], ub, "SemiBold", anchor="lm")
            c.rect((bx0, yc - 9, bx1, yc + 9), (36, 38, 42), ub, r=5)
            f = max(0.0, min(1.0, Tn / self.TFULL))
            if f > 0:
                c.rect((bx0, yc - 9, bx0 + max(10, (bx1 - bx0) * f), yc + 9), col, ub, r=5)
            fp = max(0.0, min(1.0, pk / self.TFULL))
            if fp > 0 and not failed:
                px = bx0 + (bx1 - bx0) * fp
                c.rect((px - 2, yc - 13, px + 2, yc + 13), L.INK, ub * 0.9)
            c.text((x1 - 22, yc), f"{(pk if failed else Tn):.1f}", 24, col if failed else L.INK, ub, "SemiBold",
                   anchor="rm")

    def notes(self):
        out = []
        gone = sorted((self.fail_time(d), d) for d in ORDER if self.fail_time(d) is not None)
        if gone and gone[0][1] == "pozidriv":
            tf = gone[0][0]
            out.append((tf + 1.4, tf + 5.6, ["Pozidriv first? Driven straight, its walls stand",
                                             "upright and it never climbs out. Held 6° off, they",
                                             "lean, and on a waxed screw that is enough."]))
        tf_sq, tf_hx = self.fail_time("square"), self.fail_time("hex")
        if tf_sq and tf_hx:
            t0 = gone[0][0] + 5.8 if gone else tf_hx - 2.6
            out.append((t0, max(tf_sq, tf_hx) + 0.7, ["Robertson and hex hang on longer, but only by",
                                                      "chewing up their heads: neither takes as much",
                                                      "twist as slotted did."]))
        left = [V.NAMES[d] for d in ORDER if self.fail_time(d) is None]
        if left:
            out.append((self.dur - 3.6, self.dur, [f"{' and '.join(left)}: still holding when the drill",
                                                   "reached 15 N·m, more than twice what a strong",
                                                   "hand can twist."]))
        return out

    def frame(self, t):
        fr = super().frame(t)
        c = Canvas(fr)
        tf = self.first_fail()
        ue = fade(t, 7.2, tf - 0.4, 0.4, 0.4)
        F2.eng(c, (80, 318, 760, 318 + 62 + 7 * 32 + 14), "THE TEST, FOR ENGINEERS",
               ["ISO-standard #2 recesses and bits",
                "rigid-body contact, ~200,000 points",
                "Coulomb stick-slip, μ = 0.06 (waxed)",
                "100 N axial, bit tilted 6°",
                "drill: a spring wound to 15 N·m in 1 s",
                "a bit turning in the head unloads it",
                ("steel flows past its hardness", L.INK_SOFT)], ue, size=22)
        return c.frame()


SECTIONS["race6"] = Race6


def crop_at(img, z, cx, cy, size=(W, H)):
    """the still cropped to zoom z around (cx, cy) (fractions of the still), scaled to size; and the crop"""
    h0, w0 = img.shape[:2]
    cw, ch = w0 / z, h0 / z
    x0 = min(max(cx * w0 - cw / 2, 0), w0 - cw)
    y0 = min(max(cy * h0 - ch / 2, 0), h0 - ch)
    M = np.array([[size[0] / cw, 0, -x0 * size[0] / cw], [0, size[1] / ch, -y0 * size[1] / ch]], np.float32)
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_AREA if z < 1.5 else cv2.INTER_LANCZOS4), (x0, y0, cw, ch)


def unit(v):
    n = math.hypot(v[0], v[1]) or 1.0
    return (v[0] / n, v[1] / n)


def dashed(c, p0, p1, col, a, width=3, dash=14, gap=10):
    L_ = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    u = unit((p1[0] - p0[0], p1[1] - p0[1]))
    s_ = 0.0
    while s_ < L_:
        e = min(s_ + dash, L_)
        c.line([(p0[0] + u[0] * s_, p0[1] + u[1] * s_), (p0[0] + u[0] * e, p0[1] + u[1] * e)], col, a, width)
        s_ += dash + gap


def wall_geom(m, crop, src, size=(W, H), loaded="wall_pos"):
    """the loaded wall on screen: its polyline, a point partway down, the wall's direction (down), the normal
    into the slot, the screen's 'up' and the twist direction toward the wall"""
    other = "wall_neg" if loaded == "wall_pos" else "wall_pos"
    P = [F2.to_frame(q, crop, src, size) for q in m[loaded]]
    Q = [F2.to_frame(q, crop, src, size) for q in m[other]]
    i = int(len(P) * 0.45)
    p = P[i]
    tdir = unit((P[min(i + 3, len(P) - 1)][0] - P[max(i - 3, 0)][0], P[min(i + 3, len(P) - 1)][1] - P[max(i - 3, 0)][1]))
    n = (-tdir[1], tdir[0])
    q = Q[min(i, len(Q) - 1)]
    if (q[0] - p[0]) * n[0] + (q[1] - p[1]) * n[1] < 0:
        n = (-n[0], -n[1])
    o = F2.to_frame(m["origin"], crop, src, size)
    up = unit((F2.to_frame(m["up"], crop, src, size)[0] - o[0], F2.to_frame(m["up"], crop, src, size)[1] - o[1]))
    sd = unit((F2.to_frame(m["side"], crop, src, size)[0] - o[0], F2.to_frame(m["side"], crop, src, size)[1] - o[1]))
    tw = sd if (p[0] - q[0]) * sd[0] + (p[1] - q[1]) * sd[1] > 0 else (-sd[0], -sd[1])
    return P, Q, p, tdir, n, up, tw


class Why6(Section):
    """why a bit climbs out, on the real thing: a Phillips screw and its bit cut in half, then into the cut arm of
    the cross, where the wall leans; twist, the wall's push back, and the lift it gives"""
    name, dur = "why6", 26.0
    STILL = "half_phillips"
    T_ZOOM, T_WALL, T_PUSH, T_OUT = 5.5, 10.0, 15.5, 21.0
    Z_WIDE, Z_CLOSE = 1.05, 4.0

    def view(self, t, m):
        cx0, cy0 = 0.535, 0.50
        wx = (m["wall_pos"][len(m["wall_pos"]) // 2][0] + m["wall_neg"][len(m["wall_neg"]) // 2][0]) / 2
        wy = (m["wall_pos"][len(m["wall_pos"]) // 2][1] + m["wall_neg"][len(m["wall_neg"]) // 2][1]) / 2
        if t < self.T_ZOOM:
            u = t / self.T_ZOOM
            return 1.0 + (self.Z_WIDE - 1.0) * u, cx0, cy0
        u = ease((t - self.T_ZOOM) / (self.T_WALL - self.T_ZOOM - 0.5))
        z = math.exp(math.log(self.Z_WIDE) + (math.log(self.Z_CLOSE) - math.log(self.Z_WIDE)) * u)
        z *= 1.0 + 0.04 * max(0.0, t - self.T_WALL) / (self.dur - self.T_WALL)
        return z, cx0 + (wx - cx0) * u, cy0 + (wy + 0.02 - cy0) * u

    def frame(self, t):
        img = F2.still(self.STILL)
        m = F2.still_meta(self.STILL)
        a = fade(t, 0.0, self.dur, 0.6, 0.6)
        if img is None:
            return Canvas().frame()
        z, cx, cy = self.view(t, m)
        fr, crop = crop_at(img, z, cx, cy)
        src = (img.shape[1], img.shape[0])
        c = Canvas(L.vignette(fr, 0.3))
        uk = fade(t, 0.3, self.T_WALL, 0.4, 0.4)
        c.text((80, 58), "SUSPECT #1: PERFORMANCE", 26, L.TWIST, uk, "SemiBold", spacing=3)
        c.text((80, 92), "First: how a screwdriver loses its grip", 48, L.INK, uk, "SemiBold")
        if t < self.T_ZOOM:
            ul = a * smooth((t - 1.0) / 0.4) * (1 - smooth((t - self.T_ZOOM + 0.4) / 0.3))
            ht = F2.to_frame(m["head_top"], crop, src)
            sh = F2.to_frame(m["shank"], crop, src)
            c.label((ht[0] + 190, ht[1] - 260), "the bit", ul, 40, L.INK, anchor="la", weight="SemiBold", box=True)
            c.line([(ht[0] + 185, ht[1] - 240), (ht[0] + 60, ht[1] - 170)], L.INK, ul, 3)
            c.label((sh[0] + 90, sh[1] - 300), "the screw, cut in half", ul, 40, L.INK, anchor="la", weight="SemiBold", box=True)
            c.line([(sh[0] + 85, sh[1] - 280), (sh[0] - 10, sh[1] - 230)], L.INK, ul, 3)
            big(c, ["A Phillips screw with its bit in it, cut in half."], fade(t, 0.6, self.T_ZOOM, 0.4, 0.3), size=54)
            return c.frame()
        P, Q, p, tdir, n, up, tw = wall_geom(m, crop, src)
        if t < self.T_WALL:
            big(c, ["Closer: where the cut crosses one arm of the cross,", "the bit's tip sits in a slot."],
                fade(t, self.T_ZOOM + 0.5, self.T_WALL, 0.4, 0.3), size=50)
            return c.frame()
        # the wall, and an upright line beside it: the lean
        uw = a * smooth((t - self.T_WALL) / 0.6)
        outline_open = P
        c.line(outline_open, L.TWIST, uw, 7)
        top = P[0]
        bot = (top[0] - up[0] * 480, top[1] - up[1] * 480)
        dashed(c, top, bot, L.INK, uw * 0.9, 3)
        c.label((bot[0] - 16, bot[1] - 10), "upright", uw, 30, L.INK, anchor="rd", weight="SemiBold", box=True)
        c.label((P[-1][0] + 24, P[-1][1] + 20), "the wall: leans 4°", uw, 32, L.TWIST, anchor="la", weight="SemiBold", box=True)
        if t < self.T_PUSH:
            big(c, ["The slot's walls aren't upright:", "they lean, about 4 degrees."], fade(t, self.T_WALL + 0.4, self.T_PUSH, 0.4, 0.3),
                size=52)
            return c.frame()
        # the forces at the wall
        up_ = a * smooth((t - self.T_PUSH) / 0.5)
        L1 = 170
        p2 = P[int(len(P) * 0.72)]                   # the twist, lower down the wall, so it doesn't hide under the push back
        c.arrow((p2[0] + n[0] * 24 - tw[0] * L1, p2[1] + n[1] * 24 - tw[1] * L1), (p2[0] + n[0] * 24, p2[1] + n[1] * 24),
                L.TWIST, up_, width=12, head=30)
        c.label((p2[0] + n[0] * 24 - tw[0] * (L1 + 16), p2[1] + n[1] * 24 - tw[1] * (L1 + 16)), "twist", up_, 34, L.TWIST,
                anchor="lm", weight="SemiBold", box=True)
        ub = a * smooth((t - self.T_PUSH - 1.4) / 0.5)
        c.arrow((p[0] - n[0] * 4, p[1] - n[1] * 4), (p[0] + n[0] * 190, p[1] + n[1] * 190), L.INK, ub, width=10, head=28)
        c.label((p[0] + n[0] * 210, p[1] + n[1] * 210 + 46), "the wall pushes back", ub, 32, L.INK, anchor="mm",
                weight="SemiBold", box=True)
        ul = a * smooth((t - self.T_PUSH - 2.8) / 0.5)
        c.arrow((p[0] + n[0] * 60, p[1] + n[1] * 60), (p[0] + n[0] * 60 + up[0] * 150, p[1] + n[1] * 60 + up[1] * 150), L.FAIL,
                ul, width=12, head=30)
        c.label((p[0] + n[0] * 60 + up[0] * 175, p[1] + n[1] * 60 + up[1] * 175), "lift", ul, 34, L.FAIL, anchor="mb",
                weight="SemiBold", box=True)
        if t < self.T_OUT:
            big(c, ["Twist, and the bit presses on that wall. It leans, so it pushes", "back at an angle, and part of that push lifts the bit."],
                fade(t, self.T_PUSH + 0.3, self.T_OUT, 0.4, 0.3), size=46)
        else:
            big(c, ["Friction and your push hold it down, up to a point.", "Push too little, and the bit climbs out: cam-out."],
                fade(t, self.T_OUT, self.dur, 0.4, 0.5), size=48)
            F2.eng(c, (60, 170, 690, 482), "THE LAW, FOR ENGINEERS",
                   ["lift = N sin θ    grip = μ N cos θ",
                    ("climbs when  tan θ > μ", L.TWIST),
                    "twist when it climbs:",
                    ("T = F · r · s / (sin θ − μ)", L.TWIST),
                    ("F push, r lever, s share that turns", L.INK_SOFT)], fade(t, self.T_OUT + 0.6, self.dur, 0.5, 0.5), size=23)
        return c.frame()

    def cues(self):
        return [(self.T_ZOOM, "whoosh", {"dur": 0.8, "vel": 0.4}), (self.T_WALL, "tick", {"vel": 0.6}),
                (self.T_PUSH, "tick", {"vel": 0.6}), (self.T_PUSH + 1.4, "tick", {"vel": 0.6}), (self.T_PUSH + 2.8, "pop", {"vel": 0.5})]


SECTIONS["why6"] = Why6


class Rank6(Section):
    """the race's order next to what people buy: it doesn't match. And Phillips came fifth partly on purpose."""
    name, dur = "rank6", 19.0

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.4, 0.6)
        c.text((80, 58), "SUSPECT #1: PERFORMANCE", 26, L.TWIST, a, "SemiBold", spacing=3)
        c.text((80, 92), "Best grip vs. best seller", 50, L.INK, a, "SemiBold")
        # the race order
        res = []
        for d in ORDER:
            js = F2.res(f"race4_{d}")
            res.append((js["T_fail"] if js["outcome"] != "held" else 99.0, d, js))
        res.sort(key=lambda x: -x[0])
        x0, y0 = 160, 250
        c.text((x0, y0 - 40), "HOW HARD YOU CAN TWIST BEFORE IT LETS GO", 22, L.INK_SOFT, a, "SemiBold", spacing=2)
        for k, (T, d, js) in enumerate(res):
            uk = a * smooth((t - 0.5 - 0.25 * k) / 0.4)
            y = y0 + 20 + k * 92
            c.text((x0, y + 30), f"{k + 1}", 44, L.INK_DIM, uk, "Display", anchor="lm")
            c.text((x0 + 60, y + 30), V.NAMES[d], 44, L.DRIVE_COL[d], uk, "SemiBold", anchor="lm")
            if js["outcome"] == "held":
                s, col = "held past 15 N·m", L.HOLD
            else:
                s, col = (f"popped out at {T:.1f} N·m" if js["outcome"] == "cam-out" else f"stripped at {T:.1f} N·m"), L.FAIL
            c.text((x0 + 340, y + 30), s, 32, col, uk, "Medium", anchor="lm")
            if d == "slotted":
                c.text((x0 + 340, y + 66), "(but a light sideways nudge slides it out)", 22, L.INK_SOFT, uk, "Regular", anchor="lm")
        # the best sellers
        xb = 1240
        ub = a * smooth((t - 2.4) / 0.4)
        c.text((xb, y0 - 40), "WHAT PEOPLE BUY: SCREWS AND DRIVERS", 22, L.INK_SOFT, ub, "SemiBold", spacing=2)
        c.rect((xb, y0, 1840, y0 + 150), (28, 22, 22), 0.9 * ub, r=14)
        c.text((xb + 30, y0 + 46), "CANADA", 30, CA_RED, ub, "Display", anchor="lm")
        c.text((xb + 30, y0 + 104), "Robertson", 48, L.DRIVE_COL["square"], ub, "SemiBold", anchor="lm")
        c.text((1810, y0 + 104), "3rd", 44, L.INK_SOFT, ub, "Display", anchor="rm")
        c.rect((xb, y0 + 180, 1840, y0 + 330), (22, 24, 30), 0.9 * ub, r=14)
        c.text((xb + 30, y0 + 226), "USA", 30, US_BLUE, ub, "Display", anchor="lm")
        c.text((xb + 30, y0 + 284), "Phillips", 48, L.DRIVE_COL["phillips"], ub, "SemiBold", anchor="lm")
        c.text((1810, y0 + 284), "5th", 44, L.INK_SOFT, ub, "Display", anchor="rm")
        c.text((xb, y0 + 372), "place in our race", 24, L.INK_SOFT, ub, "Regular")
        if t < 10.5:
            big(c, ["The winner, Torx, isn't either country's favourite.", "And America's favourite came 5th."],
                fade(t, 3.4, 10.5, 0.4, 0.4), size=52, y=930)
        else:
            big(c, ["Phillips pops out partly on purpose: its 1949 design kept", "“a small amount of throw-out”, so power drivers kick out."],
                fade(t, 10.5, self.dur, 0.4, 0.6), size=44, y=930)
            source(c, "US patent 2,474,994 (1949); the 1936 original wanted “no tendency of the driver to cam out” (US 2,046,839)",
                   fade(t, 10.5, self.dur, 0.4, 0.6))
        return c.frame()

    def cues(self):
        return [(0.5 + 0.25 * k, "tick", {"vel": 0.6}) for k in range(6)] + [(2.4, "ding", {"vel": 0.7})]


class Side6(F5.Side5):
    """the sideways test, introduced: slotted did well in the race, but it has a weak spot; and the weak spot
    is why Robertson invented his screw"""
    name = "side6"
    T_IN = 4.6
    dur = F5.Side5.dur + T_IN

    def frame(self, t):
        if t < self.T_IN:
            fr = F2.blended("side", 0.0, F2.SIDE_N)[0]
            c = Canvas(blurred(fr, 10, 0.6))
            a = fade(t, 0.0, self.T_IN, 0.3, 0.4)
            c.text((80, 58), "SUSPECT #1: PERFORMANCE", 26, L.TWIST, a, "SemiBold", spacing=3)
            c.text((W / 2, 380), "Slotted did well in the race: second only to Torx.", 58, L.INK, a, "Display", anchor="mm")
            c.text((W / 2, 520), "But it has a weak spot. A slot has walls on two sides only,", 46, L.INK,
                   a * smooth((t - 1.2) / 0.4), "SemiBold", anchor="mm")
            c.text((W / 2, 584), "so the blade can slide out sideways.", 46, L.INK, a * smooth((t - 1.2) / 0.4), "SemiBold",
                   anchor="mm")
            return c.frame()
        tt = t - self.T_IN
        fr = super().frame(tt)
        if tt < self.TS + 3.0:
            return fr
        c = Canvas(fr)
        u = fade(tt, self.TS + 3.0, F5.Side5.dur, 0.5, 0.6)
        c.text((W / 2, 660), "A slotted screwdriver slipping out is what sent P. L. Robertson", 40, L.DRIVE_COL["square"], u,
               "SemiBold", anchor="mm")
        c.text((W / 2, 712), "to invent a better screw. More on him later.", 40, L.DRIVE_COL["square"], u, "SemiBold", anchor="mm")
        return c.frame()

    def cues(self):
        return [(0.0, "whoosh", {"dur": 0.35, "vel": 0.5})] + [(t + self.T_IN, k, p) for t, k, p in super().cues()]


SECTIONS["side6"] = Side6


# ---------------- the taper: say it's the punch, in the factory
class Taper6(F4.Taper):
    name = "taper6"
    PULL_LABEL = "PULL NEEDED TO GET THE PUNCH OUT"
    SUBTITLE = "in the factory: a screw head cut in half as the punch goes in and comes back out · not to scale"

    def captions(self):
        return [(0.0, self.T_IN[1] + 0.2, ["In the factory, the punch presses into the head. Nothing is cut away:",
                                           "the steel is squeezed aside and flows up around the punch."]),
                (self.T_FORM[0], self.T_FORM[1], ["With a straight punch, the steel “falls away” from it: the recess comes out",
                                                  "the wrong size. A tapered punch keeps the steel pressed against it."]),
                (self.T_GRIP[0], self.T_OUT[0], ["Squeezed steel springs back and grips the punch,",
                                                 "like a cork in a bottle."]),
                (self.T_OUT[0], self.T_OUT[1] + 0.4, ["Pulled out, a straight punch rubs the whole way: screws stick to it, and punches break.",
                                                      "A tapered punch lets go the moment it lifts."]),
                (self.T_TRADE[0], self.T_TRADE[1], ["So the recess walls taper: enough for the punch to form them and get out,",
                                                    "not so much that your screwdriver's bit climbs out later."]),
                (self.T_STRAIGHT[0], self.dur, ["Straight walls can be made, with tricks: Torx's rounded lobes and pointed punch",
                                                "steer the steel outward; Pozidriv adds grooves that push it back against the punch."])]


SECTIONS["taper6"] = Taper6


# ---------------- the verdict: Pozidriv in its own words
class Verdict6(F4.Verdict4):
    name = "verdict6"

    def rows(self):
        out = []
        for d, head, line in super().rows():
            if d == "pozidriv":
                head = "Grips well, if you keep it straight"
                line = "First out of the race, held 6° off. Driven straight, its upright flanks never let it climb."
            out.append((d, head, line))
        return out


SECTIONS["verdict6"] = Verdict6


class CutWalls6(Section):
    """the real walls, side by side: Phillips leans 4.1 degrees, Torx stands upright. Each still is the
    half-section, looking down past the cut, so you can see which screw it is."""
    name, dur = "cutwalls6", 24.0
    TW, TH = 860, 560

    def tile(self, c, name, t, t0, x0, y0, title, sub, col, lean_txt, a):
        img = F2.still(name)
        m = F2.still_meta(name)
        if img is None:
            return
        u = a * smooth((t - t0) / 0.8)
        z = 1.9 + 0.12 * ease((t - t0) / 14.0)
        tile, crop = crop_at(img, z, 0.53, 0.52, size=(self.TW, self.TH))
        c.flush()
        arr = np.asarray(c.base).copy()
        reg = arr[y0:y0 + self.TH, x0:x0 + self.TW, :3].astype(np.float32)
        arr[y0:y0 + self.TH, x0:x0 + self.TW, :3] = (reg * (1 - u) + tile * u).astype(np.uint8)
        c.base = Image.fromarray(arr, "RGBA")
        c.rect((x0, y0, x0 + self.TW, y0 + self.TH), None, u, outline=(70, 72, 76), width=2)
        c.text((x0, y0 - 64), title, 40, col, u, "SemiBold")
        c.text((x0 + self.TW, y0 - 58), lean_txt, 32, L.INK, u, "SemiBold", anchor="ra")
        c.text((x0, y0 + self.TH + 16), sub, 26, L.INK_SOFT, u, "Regular")
        uw = a * smooth((t - 6.0) / 0.8)
        if uw > 0 and "wall_pos" in m:
            src = (img.shape[1], img.shape[0])
            P, Q, p, tdir, n, up, tw = wall_geom(m, crop, src, size=(self.TW, self.TH))
            P = [(x0 + x, y0 + y) for x, y in P]
            c.line(P, col, uw, 6)
            top = P[0]
            dashed(c, top, (top[0] - up[0] * 300, top[1] - up[1] * 300), L.INK, uw * 0.9, 3)

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((W / 2, 70), "The real walls, cut where the bit pushes", 46, L.INK, a, "SemiBold", anchor="mm")
        js_p = F2.res("mu06_phillips")
        self.tile(c, "half_phillips", t, 0.6, 80, 210, "Phillips", f"an instant before it climbed out at {js_p['T_fail']:.1f} N·m",
                  L.DRIVE_COL["phillips"], "wall leans 4.1°", a)
        self.tile(c, "half_torx", t, 2.0, 980, 210, "Torx", "twisted to 5 N·m, and still holding",
                  L.DRIVE_COL["torx"], "wall upright: 0°", a)
        u = a * smooth((t - 8.0) / 0.8)
        c.text((80, 830), "dashed line: upright. Coloured line: the wall the bit pushes on.", 28, L.INK_SOFT, u, "Medium")
        big(c, ["Phillips's wall leans just enough for the bit to ride up it.", "Torx's stands straight: nothing to climb."],
            fade(t, 4.0, self.dur, 0.6, 0.8), size=46, y=960)
        return c.frame()


SECTIONS["cutwalls6"] = CutWalls6


SECTIONS["rank6"] = Rank6
ruled("ruled_perf", 0, ["The best performer isn't the best seller,", "on either side of the border."], bg_race)



# ================================================================== suspect 2: durability
class Durable6(Section):
    """four plain beats: bits wear out; a worn tip slips out more easily; new vs worn-out; when something
    finally breaks, is it the screw or the bit?"""
    name, dur = "durable6", 44.0
    KICK = "SUSPECT #2: DURABILITY"
    T_CARDS = 4.2                                   # into the last beat: the test explained first, then what broke
    T_TIP, T_BARS, T_BREAK = 10.0, 19.5, 29.5

    def head(self, c, title, a, sub=None):
        c.text((80, 58), self.KICK, 26, L.TWIST, a, "SemiBold", spacing=3)
        c.text((80, 92), title, 50, L.INK, a, "SemiBold")
        if sub:
            c.text((80, 160), sub, 26, L.INK_SOFT, a, "Regular")

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < self.T_TIP:
            return self.wear(t, a * fade(t, 0.0, self.T_TIP, 0.01, 0.4))
        if t < self.T_BARS:
            return self.tip(t - self.T_TIP, a * fade(t, self.T_TIP, self.T_BARS, 0.4, 0.4))
        if t < self.T_BREAK:
            return self.bars(t - self.T_BARS, a * fade(t, self.T_BARS, self.T_BREAK, 0.4, 0.4))
        return self.broke(t - self.T_BREAK, a * fade(t, self.T_BREAK, self.dur, 0.4, 0.01))

    # 1. bits wear out
    def wear(self, tt, a):
        img = F2.still("worn")
        if img is not None:
            fr, crop = F2.kenburns(img, tt, self.T_TIP, 1.0, 1.06, (0.5, 0.52), (0.5, 0.5))
        else:
            fr, crop = np.full((H, W, 3), L.BG, np.uint8), None
        c = Canvas(L.vignette(fr, 0.3))
        self.head(c, "Screwdriver bits wear out", a)
        sm = F2.still_meta("worn")
        for k, (r, lab, col, note) in enumerate((("0.0", "new", L.HOLD, "sharp edges, flat faces"),
                                                 ("0.1", "worn out", L.TWIST, "tips rounded, faces worn back"))):
            if r in sm and crop is not None:
                x, y = F2.to_frame(sm[r], crop, (img.shape[1], img.shape[0]))
                c.label((x, y - 90), lab, a * smooth((tt - 0.8 - 0.5 * k) / 0.5), 44, L.INK, anchor="ma", box=True)
                # where the wear is: the tip, ringed, with what changed
                uh = a * smooth((tt - 4.0 - 0.6 * k) / 0.5)
                if uh > 0:
                    c.d.ellipse((x - 190, y - 40, x + 190, y + 230), outline=L.rgba(col, uh), width=7)
                    c.label((x, y + 250), note, uh, 34, col, anchor="ma", weight="SemiBold", box=True)
        big(c, ["Every screw wears its bit down a little.", "A drywaller wears out a Phillips bit in 500 to 750 screws."],
            a * smooth((tt - 2.0) / 0.4), size=48, y=950)
        source(c, "Adler, “Testing and Understanding Screwdriver Bit Wear”, MS thesis, Virginia Tech (1998)", a * smooth((tt - 2.0) / 0.4))
        return c.frame()

    # 2. a worn tip slips out more easily
    def tip(self, tt, a):
        c = Canvas()
        self.head(c, "A worn tip slips out more easily", a)
        cx, y0, y1, y2 = 700, 170, 430, 790          # shaft top, where the taper starts, the tip
        hw, tw = 210, 60                             # half-widths: shaft, and the new tip
        wear = 46 * smooth((tt - 2.0) / 1.2)         # how far the tip's sides wear back (drawn far bigger than real)
        steel = (92, 96, 104)
        c.poly([(cx - hw, y0), (cx + hw, y0), (cx + hw, y1), (cx + tw, y2), (cx - tw, y2), (cx - hw, y1)], steel, a)
        c.text((cx, y0 + 60), "a screwdriver's tip,", 30, L.INK, a, "SemiBold", anchor="mm")
        c.text((cx, y0 + 100), "from the side", 30, L.INK, a, "SemiBold", anchor="mm")
        uw = a * smooth((tt - 2.0) / 0.6)
        for sgn in (-1, 1):
            new_l = [(cx + sgn * hw, y1), (cx + sgn * tw, y2)]
            worn_l = [(cx + sgn * hw, y1), (cx + sgn * (tw - wear), y2)]
            c.poly([new_l[0], new_l[1], worn_l[1]], L.TWIST, 0.9 * uw)
            c.line(new_l, L.INK, a, 5)
            c.line(worn_l, L.TWIST, uw, 7)
        c.line([(cx - tw, y2), (cx + tw, y2)], L.INK, a, 5)
        c.label((cx + tw + 50, y2 - 20), "new", a, 40, L.INK, anchor="lm", box=True)
        c.label((cx - tw - 50, y2 - 20), "worn", uw, 40, L.TWIST, anchor="rm", box=True)
        c.line([(cx + tw - wear / 2, y2 - 70), (cx + 360, y2 - 210)], L.TWIST, uw, 3)
        c.text((cx + 370, y2 - 240), "worn away: about the thickness", 30, L.TWIST, uw, "SemiBold")
        c.text((cx + 370, y2 - 202), "of a sheet of paper (drawn bigger)", 30, L.TWIST, uw, "SemiBold")
        ue = a * smooth((tt - 4.5) / 0.5)
        F2.eng(c, (1260, 230, 1860, 470), "FOR ENGINEERS",
               ["face lean, new:    5.2°",
                ("worn 0.1 mm at the tip:", L.INK_SOFT),
                ("  +atan(0.1 / 2.5) = 7.5°", L.TWIST),
                ("wear drawn ~10× bigger here", L.INK_SOFT)], ue, size=23)
        big(c, ["The tip wears down the most, so its sides slope more.", "More slope, and the bit rides up and out more easily."],
            a * smooth((tt - 1.0) / 0.4), size=46, y=960)
        return c.frame()

    # 3. new vs worn out
    def bars(self, tt, a):
        c = Canvas()
        self.head(c, "New bit vs. worn-out bit", a, "how hard you can twist before the bit slips out (N·m; a strong hand manages 3 to 6)")
        rows = [("phillips", "mu06_phillips", "wax_used10_phillips"), ("square", "mu06_square", "wax_used10_square"),
                ("torx", "mu06_torx", "wax_used10_torx")]
        x0, x1 = 560, 1500
        sc = (x1 - x0) / 10.0
        for k, (d, new, worn) in enumerate(rows):
            y = 270 + k * 200
            uk = a * smooth((tt - 0.3 - 0.5 * k) / 0.5)
            c.text((80, y + 50), V.NAMES[d], 50, L.DRIVE_COL[d], uk, "SemiBold", anchor="lm")
            for j, (lab, key) in enumerate((("new", new), ("worn out", worn))):
                T = F4.climb(key)
                yy = y + j * 60
                c.text((x0 - 20, yy + 22), lab, 30, L.INK_SOFT, uk, "Medium", anchor="rm")
                if T is None or T == "missing":
                    g = ease((tt - 0.6 - 0.5 * k - 0.3 * j) / 0.8)
                    c.rect((x0, yy, x0 + (x1 - x0) * g, yy + 44), L.HOLD, 0.85 * uk, r=8)
                    c.text((x1 + 16, yy + 22), "never slipped", 32, L.HOLD, uk * smooth((tt - 1.2 - 0.5 * k) / 0.3), "SemiBold", anchor="lm")
                else:
                    g = ease((tt - 0.6 - 0.5 * k - 0.3 * j) / 0.8)
                    c.rect((x0, yy, x0 + max(10, T * sc * g), yy + 44), L.FAIL, 0.85 * uk, r=8)
                    c.text((x0 + T * sc * g + 16, yy + 22), f"slipped at {T:.1f}", 32, L.FAIL, uk, "SemiBold", anchor="lm")
        big(c, ["Worn out, the Phillips bit slips at half the twist.", "Torx never slipped, new or worn."],
            a * smooth((tt - 2.4) / 0.4), size=50, y=960)
        source(c, "Our simulation: screws as in the race, bit straight, 100 N push; worn out = 0.1 mm off the tip", a)
        return c.frame()

    # 4. what breaks
    def broke(self, tt, a):
        c = Canvas()
        self.head(c, "Twist until something breaks: the screw, or the bit?", a)
        ui = a * fade(tt, 0.0, self.T_CARDS, 0.4, 0.4)
        if ui > 0:
            # how we got here: worn bits slip sooner; but what if you keep twisting? a lab test answered it
            c.text((W / 2, 400), "Slipping is one way a drive fails. Keep twisting harder,", 50, L.INK, ui, "SemiBold", anchor="mm")
            c.text((W / 2, 470), "and something finally breaks. But which part?", 50, L.INK, ui, "SemiBold", anchor="mm")
            c.text((W / 2, 600), "Torx's maker tested it: Phillips and Torx drivers, each twisted in its own screw", 36, L.INK_SOFT,
                   ui * smooth((tt - 1.2) / 0.4), "Medium", anchor="mm")
            c.text((W / 2, 650), "until something gave way, 10 times each.", 36, L.INK_SOFT, ui * smooth((tt - 1.2) / 0.4), "Medium",
                   anchor="mm")
            source(c, "Infastech (Torx's maker), US patent 9,682,464 (2017)", ui)
            return c.frame()
        tt = tt - self.T_CARDS
        cols = [("phillips", "Phillips", "THE SCREW", "The screw's head was chewed up", "in all 10 tests.", L.FAIL, None),
                ("torx", "Torx", "THE BIT", "The bit broke; the screw was fine,", "in all 10 tests.", L.HOLD,
                 "and only after 58% more twist")]
        for k, (d, name, what, l1, l2, col, extra) in enumerate(cols):
            x = 520 + k * 880
            uk = a * smooth((tt - 0.3 - 0.9 * k) / 0.4)
            c.rect((x - 390, 210, x + 390, 760), (24, 26, 30), 0.92 * uk, r=20)
            c.text((x, 280), name, 64, L.DRIVE_COL[d], uk, "Display", anchor="mm")
            c.text((x, 430), what, 96, col, uk, "Display", anchor="mm")
            c.text((x, 560), l1, 34, L.INK, uk, "Medium", anchor="mm")
            c.text((x, 604), l2, 34, L.INK, uk, "Medium", anchor="mm")
            if extra:
                c.text((x, 690), extra, 34, L.TWIST, uk * smooth((tt - 1.8) / 0.4), "SemiBold", anchor="mm")
        big(c, ["A chewed-up screw is stuck in your project.", "A broken bit, you just replace."],
            a * smooth((tt - 2.6) / 0.4), size=52, y=950)
        source(c, "Infastech (Torx's maker), US patent 9,682,464 (2017): 10 trials each; mean torque to failure 1.059 (cross) vs 1.669 (Torx)", a)
        return c.frame()

    def cues(self):
        return [(self.T_TIP - 0.1, "whoosh", {"dur": 0.35, "vel": 0.4}), (self.T_TIP + 2.0, "tick", {"vel": 0.6}),
                (self.T_BARS - 0.1, "whoosh", {"dur": 0.35, "vel": 0.4})] + \
               [(self.T_BARS + 0.6 + 0.5 * k, "tick", {"vel": 0.5}) for k in range(3)] + \
               [(self.T_BREAK + self.T_CARDS + 0.3, "clack", {"vel": 0.9}), (self.T_BREAK + self.T_CARDS + 1.2, "ding", {"vel": 0.7})]


SECTIONS["durable6"] = Durable6
ruled("ruled_dur", 1, ["Torx lasts longest. Phillips wears out first,", "and it's still America's favourite."], bg_worn)

# ================================================================== suspect 3: cost
class Cost6(Section):
    """same seller, same screw, only the drive changed: a few percent either way. And the bits cost the same."""
    name, dur = "cost6", 25.0
    T_BITS = 12.6

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.5, 0.8)
        c = Canvas()
        P = data()["prices_2026"]
        c.text((80, 58), "SUSPECT #3: COST", 26, L.TWIST, a, "SemiBold", spacing=3)
        if t < self.T_BITS:
            u0 = fade(t, 0.0, self.T_BITS, 0.4, 0.4) * a
            c.text((80, 92), "Same seller, same screw: only the drive changes", 50, L.INK, u0, "SemiBold")
            for k, st in enumerate(P["us_sets"]):
                x0 = 140 + k * 870
                uk = u0 * smooth((t - 0.4 - 1.2 * k) / 0.4)
                c.text((x0, 230), st["name"], 28, L.INK, uk, "SemiBold")
                c.text((x0, 268), "US dollars per 100 screws", 22, L.INK_SOFT, uk, "Regular")
                items = list(st["per100"].items())
                base = 300
                for j, (d, p) in enumerate(items):
                    x = x0 + 70 + j * 250
                    g = ease((t - 0.6 - 1.2 * k - 0.15 * j) / 0.8)
                    hb = 340 * p / 15.0 * g
                    c.rect((x, 720 - hb, x + 150, 720), L.DRIVE_COL[d], uk, r=8)
                    c.text((x + 75, 720 - hb - 14), f"${p:.2f}", 40, L.DRIVE_COL[d], uk * smooth((t - 1.2 - 1.2 * k) / 0.3),
                           "Display", anchor="md")
                    c.text((x + 75, 740), V.NAMES[d], 30, L.INK, uk, "SemiBold", anchor="ma")
                c.line([(x0 + 40, 720), (x0 + 800, 720)], L.INK_DIM, uk, 2)
            c.text((W / 2, 808), "In Canada, Home Depot stocks no matching #8 Phillips wood screw to compare: it's almost all square.",
                   26, L.INK_SOFT, u0 * smooth((t - 2.4) / 0.4), "Regular", anchor="mm")
            big(c, ["No drive is always cheapest:", "it moves the price 5–30%, either way."], fade(t, 3.6, self.T_BITS, 0.4, 0.4),
                size=52, y=950)
            source(c, "Fastener SuperStore, Kanebridge parts 130844/130826/526965 and 445454/503878/568882, carton prices, 1 Dec 2026",
                   u0)
        else:
            tt = t - self.T_BITS
            u0 = fade(t, self.T_BITS, self.dur, 0.4, 0.8) * a
            c.text((80, 92), "And the matching bits? One brand, both countries", 50, L.INK, u0, "SemiBold")
            for k, key in enumerate(("ca", "us")):
                b = P["bits"][key]
                y = 300 + k * 260
                uk = u0 * smooth((tt - 0.3 - 0.8 * k) / 0.4)
                c.text((140, y - 40), ("CANADA  " if key == "ca" else "USA  ") + b["what"].split(",")[0], 30,
                       CA_RED if key == "ca" else US_BLUE, uk, "SemiBold")
                for j, (d, lab) in enumerate((("phillips", "PH2"), ("square", "SQ2"), ("torx", b["torx_size"]))):
                    x = 140 + j * 420
                    c.rect((x, y, x + 380, y + 130), (26, 28, 32), 0.92 * uk, r=16, outline=L.DRIVE_COL[d], width=3)
                    c.text((x + 30, y + 65), lab, 44, L.DRIVE_COL[d], uk, "Display", anchor="lm")
                    c.text((x + 350, y + 65), f"${b[d]:.2f}", 52, L.INK, uk, "Display", anchor="rm")
            big(c, ["Phillips, square or Torx bits: the same price.", "Cost can't explain the split."],
                fade(tt, 2.4, self.dur - self.T_BITS, 0.4, 0.6), size=52, y=950)
            source(c, "DeWalt MAXFIT ULTRA 2 in. bits: 15-packs, Home Depot Canada (CAD); 2-packs, Home Depot US (USD), 1 Dec 2026", u0)
        return c.frame()

    def cues(self):
        return [(0.6 + 1.2 * k + 0.15 * j, "tick", {"vel": 0.5}) for k in range(2) for j in range(3)] + \
               [(self.T_BITS - 0.1, "whoosh", {"dur": 0.4, "vel": 0.5})] + \
               [(self.T_BITS + 0.3 + 0.8 * k, "ding", {"vel": 0.6}) for k in range(2)]


SECTIONS["cost6"] = Cost6
ruled("ruled_cost", 2, ["No drive is reliably cheaper,", "and the bits cost exactly the same."], bg_pair)

# ================================================================== suspect 4: ease of making
MADE6_LINES = [
    (0.4, 5.2, ["Screws start as steel wire. A machine called a header", "cuts off a short piece, a slug, for each one."]),
    (5.4, 10.6, ["Then a ram hammers the end of the slug. Each hit is a “blow”.", "The first blow squashes it into a rough head."]),
    (10.8, 15.6, ["A second blow, with a punch on the ram shaped like the bit,", "finishes the head and presses the recess in, both at once."]),
    (15.8, 20.2, ["Nothing is cut away: the steel flows like very stiff clay.", "(Here the pushed-aside steel just vanishes; really, it flows into the head.)"])]
PUNCH_NOTES = {"slotted": ["usually sawn;", "slot punch: short-lived"],
               "phillips": ["thin fins:", "“wears rapidly”"],
               "square": ["a plain square;", "walls must taper"],
               "torx": ["stubby lobes:", "“long life”"]}


class Made6(F4.Made):
    """how every recess is made (one punch, one blow), then the punches side by side: which is fussiest?"""
    name, dur = "made6", 40.0
    T_STILL = 20.4
    SPEED = 10.0 / 20.4

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < self.T_STILL:
            fr, i0, i1, w = F2.blended("punch_phillips", min(t * self.SPEED, 9.95), 300)
            c = Canvas(L.vignette(fr, 0.3))
            c.text((80, 58), "SUSPECT #4: EASE OF MAKING", 26, L.TWIST, a, "SemiBold", spacing=3)
            c.text((80, 92), "Every recess is punched, not cut", 48, L.INK, a, "SemiBold")
            for t0, t1, lines in MADE6_LINES:
                c.caption(lines, fade(t, t0, t1, 0.4, 0.4), size=38)
            return c.frame()
        img = F2.still("punches")
        tt = t - self.T_STILL
        fr, crop = F2.kenburns(img, tt, self.dur - self.T_STILL, 1.0, 1.05) if img is not None else (np.full((H, W, 3), L.BG, np.uint8), None)
        c = Canvas(L.blackout(L.vignette(fr, 0.3), 0.25))
        pm = F2.still_meta("punches")
        c.text((80, 58), "SUSPECT #4: EASE OF MAKING", 26, L.TWIST, a, "SemiBold", spacing=3)
        c.text((80, 92), "The six punches", 48, L.INK, a, "SemiBold")
        for k, d in enumerate(ORDER):
            if d in pm and crop is not None:
                x, y = F2.to_frame(pm[d], crop, (img.shape[1], img.shape[0]))       # the punch's tip
                ak = a * smooth((tt - 0.4 - 0.25 * k) / 0.5)
                c.label((x, y - 250), V.NAMES[d], ak, 36, L.DRIVE_COL[d], anchor="ma", weight="SemiBold", box=True)
                for j, ln in enumerate(PUNCH_NOTES.get(d, [])):
                    c.text((x, y - 186 + 32 * j), ln, 24, L.INK, a * smooth((tt - 4.5 - 0.3 * k) / 0.5), "Medium", anchor="ma")
        if tt < 9.0:
            big(c, ["Same machine, same two hammer blows, for all six."], fade(tt, 0.6, 9.0, 0.4, 0.4), size=54)
        else:
            big(c, ["The fussiest punch to keep alive? Phillips's.", "One can be worn out after 10,000 to 20,000 heads."],
                fade(tt, 9.0, self.dur - self.T_STILL, 0.4, 0.6), size=50)
        source(c, "Punch wear: US 4,202,244 (1980); 10,000–20,000 heads: US 3,945,071; Torx: US 3,584,667; slots: US 2,182,092",
               a * smooth((tt - 4.5) / 0.5))
        return c.frame()

    def cues(self):
        return [(self.T_STILL - 0.1, "whoosh", {"dur": 0.35, "vel": 0.5})] + \
               [(self.T_STILL + 0.4 + 0.25 * k, "tick", {"vel": 0.5}) for k in range(6)]


SECTIONS["made6"] = Made6
ruled("ruled_make", 3, ["All six are punched the same way,", "and Phillips's punch is the fussiest."], bg_punch)


# ================================================================== the answer: history
class Canada6(F4.Canada4):
    name = "canada6"

    def frame(self, t):
        if t < self.T_MAP:
            img = F2.still("robertson")
            fr = F2.kenburns(img, t, self.T_MAP, 1.0, 1.12, (0.5, 0.5), (0.45, 0.55))[0] if img is not None else np.full((H, W, 3), L.BG, np.uint8)
            c = Canvas(L.vignette(fr, 0.3))
            c.title("Why Canada uses Robertson", fade(t, 0.6, self.T_MAP, 0.6, 0.5), y=160, size=72)
            big(c, ["The answer isn't in the metal.", "It's in a business deal that never happened."], fade(t, 2.0, self.T_MAP, 0.5, 0.4),
                size=54)
            return c.frame()
        return super().frame(t)


F4.CANADA4["cards"][-1] = (69.0, "Habits outlive patents", [
    "Robertson kept control, and stayed Canadian. Phillips licensed everyone, and the US went Phillips.",
    "Then the tools followed: every toolbox, every bit set, every assembly line was built around one or the other.",
    "Robertson's patents ran out by 1930. A century later, the border is still there in the hardware aisle."])
SECTIONS["canada6"] = Canada6
ruled("solved", 4, ["Not performance, durability, cost or manufacturing:", "a patent, a handshake that never happened, and habit."],
      bg_map, stamp_text="CASE CLOSED", col=L.HOLD, title="History", solved=True)


# ================================================================== if Torx is best, why isn't it #1?
class Torx6(Section):
    """late, patented and fussy about sizes; but where people pick screws for the job, star drive is winning"""
    name, dur = "torx6", 36.0
    T_SIZES, T_WIN = 12.5, 23.0

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.5, 0.8)
        c = Canvas(bg_torx(t) if t < self.T_SIZES else None)
        c.text((80, 58), "IF TORX IS BEST, WHY ISN'T IT #1?", 26, L.HOLD, a, "SemiBold", spacing=3)
        if t < self.T_SIZES:
            u0 = fade(t, 0.0, self.T_SIZES, 0.4, 0.4) * a
            c.text((80, 92), "It showed up late, under patent", 50, L.INK, u0, "SemiBold")
            x0, x1, y = 200, 1720, 470
            yr0, yr1 = 1900, 2000

            def X(yr):
                return x0 + (x1 - x0) * (yr - yr0) / (yr1 - yr0)
            c.line([(x0, y), (x1, y)], L.INK_DIM, u0, 4)
            for yr in range(1900, 2001, 20):
                c.text((X(yr), y + 30), str(yr), 26, L.INK_SOFT, u0, "Regular", anchor="ma")
            ut = u0 * smooth((t - 3.0) / 0.6)
            c.rect((X(1967), y - 40, X(1988), y - 8), L.DRIVE_COL["torx"], 0.35 * ut, r=6)
            c.text(((X(1967) + X(1988)) / 2, y - 60), "patented to 1988", 26, L.DRIVE_COL["torx"], ut, "SemiBold", anchor="md")
            for k, (yr, d, lab) in enumerate(((1907, "square", "Robertson 1907"), (1936, "phillips", "Phillips 1936"),
                                              (1967, "torx", "Torx 1967"))):
                uk = u0 * smooth((t - 0.5 - 0.8 * k) / 0.4)
                c.circle((X(yr), y), 16, L.DRIVE_COL[d], uk)
                c.label((X(yr), y - 120 - 0 * k), lab, uk, 40, L.DRIVE_COL[d], anchor="md", weight="SemiBold", box=True)
            big(c, ["Torx arrived 60 years after Robertson, and was patented until 1988.",
                    "By then, every toolbox already had a Phillips screwdriver."], fade(t, 4.0, self.T_SIZES, 0.4, 0.4),
                size=46, y=930)
            source(c, "Torx: US 3,584,667 (filed 1967, granted 1971, expired 1988); by 1940, “85 percent of American screw companies” "
                      "licensed Phillips (Assembly, 2015)", fade(t, 4.0, self.T_SIZES, 0.4, 0.4))
        elif t < self.T_WIN:
            tt = t - self.T_SIZES
            u0 = fade(t, self.T_SIZES, self.T_WIN, 0.4, 0.4) * a
            c.text((80, 92), "It wants the exact bit, every time", 50, L.INK, u0, "SemiBold")
            sizes = ["T10", "T15", "T20", "T25", "T30", "T40"]
            for k, sz in enumerate(sizes):
                uk = u0 * smooth((tt - 0.3 - 0.2 * k) / 0.3)
                x = 360 + k * 240
                c.circle((x, 400), 92, (30, 34, 32), uk, outline=L.DRIVE_COL["torx"], width=4)
                c.text((x, 400), sz, 52, L.DRIVE_COL["torx"], uk, "Display", anchor="mm")
            c.text((W / 2, 560), "Each size needs its own bit: one building-screw maker sells six.", 34, L.INK_SOFT,
                   u0 * smooth((tt - 1.8) / 0.4), "Medium", anchor="mm")
            big(c, ["And big buyers stick with what they know:", "“Tradition tends to be the deciding factor.”"],
                fade(tt, 3.2, self.T_WIN - self.T_SIZES, 0.4, 0.4), size=50, y=930)
            source(c, "Bit range: GRK Fasteners (T10–T40). Quote: Assembly magazine, “Figuring Out Fastener Drive Styles”, 1 Oct 2015",
                   fade(tt, 3.2, self.T_WIN - self.T_SIZES, 0.4, 0.4))
        else:
            tt = t - self.T_WIN
            u0 = fade(t, self.T_WIN, self.dur, 0.4, 0.8) * a
            c.text((80, 92), "But it's winning, one job at a time", 50, L.INK, u0, "SemiBold")
            sh = data()["shelf_2026"]
            rows = [("Deck screws, USA", sh["deck_us"], US_BLUE), ("Deck screws, Canada", sh["deck_ca"], CA_RED),
                    ("Wood screws, USA", sh["us"], US_BLUE)]
            x0, x1 = 640, 1700
            for k, (lab, cnt, col) in enumerate(rows):
                y = 230 + k * 150
                uk = u0 * smooth((tt - 0.3 - 0.5 * k) / 0.3)
                g = ease((tt - 0.4 - 0.5 * k) / 0.8)
                f = cnt["torx"] / cnt["total"]
                c.text((x0 - 30, y + 45), lab, 40, L.INK, uk, "SemiBold", anchor="rm")
                c.rect((x0, y, x1, y + 90), (40, 42, 46), 0.8 * uk, r=10)
                c.rect((x0, y, x0 + max(12, (x1 - x0) * f * g), y + 90), L.DRIVE_COL["torx"], uk, r=10)
                c.text((x0 + max(12, (x1 - x0) * f * g) + 20, y + 45), f"{100 * f:.0f}%", 50, L.DRIVE_COL["torx"],
                       uk * smooth((tt - 1.0 - 0.5 * k) / 0.3), "Display", anchor="lm")
            c.text((x0, 700), "star drive's share of the listings on Home Depot's websites, 1 Dec 2026", 26, L.INK_SOFT, u0,
                   "Regular")
            c.text((W / 2, 790), "US car makers switched to Torx from the late 1980s; electronics are following.", 34, L.INK,
                   u0 * smooth((tt - 2.4) / 0.4), "Medium", anchor="mm")
            big(c, ["For deck screws, star drive is already", "number one, on both sides of the border."], fade(tt, 4.0, self.dur - self.T_WIN, 0.4, 0.6),
                size=54, y=950)
            source(c, "Deck and wood screws: homedepot.com / homedepot.ca listings. Cars: Assembly magazine, 2015: “OEMs and Tier suppliers "
                      "prefer fasteners with the TORX drive style”", u0)
        return c.frame()

    def cues(self):
        return [(0.5 + 0.8 * k, "tick", {"vel": 0.7}) for k in range(3)] + [(3.0, "ding", {"vel": 0.6})] + \
               [(self.T_SIZES + 0.3 + 0.2 * k, "tick", {"vel": 0.5}) for k in range(6)] + \
               [(self.T_WIN - 0.1, "whoosh", {"dur": 0.4, "vel": 0.6})] + \
               [(self.T_WIN + 1.0 + 0.5 * k, "ding", {"vel": 0.6}) for k in range(3)]


SECTIONS["torx6"] = Torx6

if __name__ == "__main__":
    s = SECTIONS[sys.argv[1]]()
    if len(sys.argv) > 2:
        for x in sys.argv[2:]:
            s.render(still=float(x))
    else:
        s.render()
