"""Cam-out: the film, section by section (1920x1080, 30 fps).

    python film.py NAME [still times...]

Every number on screen is read from the simulated runs in out/runs/ (see experiments.py).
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
import diagram as G

PLATES = os.path.join(HERE, "out", "plates")
ORDER = ["slotted", "phillips", "pozidriv", "square", "hex", "torx"]
LEAN = {"slotted": 5.0, "phillips": 4.1, "pozidriv": 0.0, "square": 3.0, "hex": 0.0, "torx": 0.0}
YEARS = {"slotted": "1400s", "phillips": "1936", "pozidriv": "1962", "square": "1908", "hex": "1910s", "torx": "1967"}


def res(key):
    return V.run(key)[0]


def any_run(drive):
    for p in ("mu10", "mu06", "mu03", "crush", "tilt6"):
        if os.path.exists(os.path.join(V.RUNS, f"{p}_{drive}.json")):
            return f"{p}_{drive}"
    raise FileNotFoundError(drive)


def plate_frame(shot, i):
    p = os.path.join(PLATES, shot, f"{i:05d}.png")
    if not os.path.exists(p):
        fr = np.zeros((H, W, 3), np.uint8)
        fr[:] = L.BG
        return fr
    return L.vignette(L.plate(p), 0.3)


@functools.lru_cache(None)
def plate_meta(shot):
    p = os.path.join(PLATES, shot, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def grid6(c, keys, t_sim, a=1.0, top=150, subs=None, replays=None, gap=40, tw=560, th=360, zwin=(-1.5, 0.4)):
    """six test panels, three across and two down"""
    x0 = (W - 3 * tw - 2 * gap) / 2
    out = []
    for k, key in enumerate(keys):
        col, row = k % 3, k // 3
        bx = int(x0 + col * (tw + gap))
        by = int(top + row * (th + 36))
        rp = replays[k] if replays else None
        ts = t_sim(key) if callable(t_sim) else t_sim
        out.append(V.tile(c, key, ts, (bx, by, bx + tw, by + th), sub=subs[k] if subs else None, a=a, replay=rp, zwin=zwin))
    return out


def ramp_time(t, t0, dur, Tmax=10.0):
    """simulated time for a test whose twist climbs from 0 to Tmax over dur seconds of film from t0"""
    u = min(max((t - t0) / dur, 0.0), 1.0)
    return V.T0 + 0.004 + u * Tmax / V.RATE


def fail_time(key, t0, dur, Tmax=10.0):
    """film time (from t0) at which a test shown with ramp_time(t, t0, dur, Tmax) fails; None if it held"""
    try:
        js = res(key)
    except FileNotFoundError:
        return None
    if js["outcome"] == "held" or js["t_fail"] is None:
        return None
    u = (js["t_fail"] - V.T0 - 0.004) * V.RATE / Tmax
    return t0 + max(0.0, u) * dur


def fail_cue(key, t):
    js = res(key)
    if js["outcome"] == "cam-out":
        return (t, "clack", {"vel": 1.0})
    return (t, "squeal", {"dur": 1.2, "vel": 0.8})


# ================================================================== sections
class Section(L.Section):
    pass


class Why(Section):
    """why a bit climbs out: a leaning wall, the forces, and friction"""
    name, dur = "why", 38.0

    def frame(self, t):
        c = Canvas()
        lean = 20.0
        a = fade(t, 0.0, self.dur, 0.8, 0.8)
        arrows = min(1.0, max(0.0, (t - 2.0) / 6.0))
        fr_ = min(1.0, max(0.0, (t - 15.0) / 2.0))
        push = min(1.0, max(0.0, (t - 21.0) / 1.5))
        geo = G.wall_scene(c, lean, arrows, a=a, push=push if push > 0 else None, friction=fr_, cx=1040, cy=470, scale=0.8)
        G.lean_marker(c, geo, lean, a * min(1, max(0, (t - 1.0) / 1.0)))
        if t < 9.0:
            c.caption(["Twist the bit and its flank presses on the recess wall."], fade(t, 1.0, 9.0))
        elif t < 15.0:
            c.caption(["If the wall leans, it pushes back at an angle,", "and part of that push lifts the bit."], fade(t, 9.0, 15.0))
        elif t < 21.0:
            c.caption(["Friction on the wall holds the bit down, up to a limit."], fade(t, 15.0, 21.0))
        elif t < 28.0:
            c.caption(["Whatever friction can't hold, your push has to.",
                       "Push too little and the bit climbs out: cam-out."], fade(t, 21.0, 28.0))
        else:
            u = fade(t, 28.0, self.dur, 0.6, 0.8)
            c.rect((180, 780, 1740, 1020), (10, 11, 13), 0.9 * u, r=18)
            c.text((W / 2, 830), "A wall that leans less than friction can hold", 40, L.INK, u, "SemiBold", anchor="mm")
            c.text((W / 2, 890), "never pushes the bit out, however hard you twist.", 40, L.INK, u, "SemiBold", anchor="mm")
            c.text((W / 2, 962), "It slips only when  tan(lean) > μ, the friction coefficient", 34, L.TWIST, u, "Medium",
                   anchor="mm")
        return c.frame()


class Leans(Section):
    """the six drives' wall leans, from the standards"""
    name, dur = "leans", 24.0

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((W / 2, 92), "How far each drive's driving walls lean", 44, L.INK, a, "SemiBold", anchor="mm")
        c.text((W / 2, 142), "from the standards: ISO 4757, ISO 8764-1, ISO 2380-1, ISO 10664, ISO 4762, US patent 2,936,010",
               22, L.INK_SOFT, a, "Regular", anchor="mm")
        tw, th = 520, 300
        for k, d in enumerate(ORDER):
            ak = a * smooth((t - 1.0 - k * 0.5) / 0.8)
            if ak <= 0:
                continue
            col, row = k % 3, k // 3
            x0 = int((W - 3 * tw - 2 * 50) / 2 + col * (tw + 50))
            y0 = int(200 + row * (th + 110))
            key = any_run(d)
            img = V.cutaway(key, V.T0, tw, th)
            c.flush()
            arr = np.asarray(c.base).copy()
            reg = arr[y0:y0 + th, x0:x0 + tw, :3].astype(np.float32)
            arr[y0:y0 + th, x0:x0 + tw, :3] = (reg * (1 - ak) + img * ak).astype(np.uint8)
            c.base = Image.fromarray(arr, "RGBA")
            c.text((x0, y0 + th + 12), V.NAMES[d], 34, L.DRIVE_COL[d], ak, "SemiBold")
            lean = LEAN[d]
            s = f"{lean:.1f}°" if lean else "0°"
            c.text((x0 + tw, y0 + th + 12), s, 34, L.INK, ak, "SemiBold", anchor="ra")
            crit = math.tan(math.radians(lean))
            if d == "slotted":
                note_, col_ = "the blade's faces; the slot's walls are straight", L.INK_SOFT
            elif lean:
                note_, col_ = f"can slip once μ < tan {lean:.1f}° = {crit:.3f}", L.FAIL
            else:
                note_, col_ = "upright: nothing to climb", L.HOLD
            c.text((x0 + tw, y0 + th + 56), note_, 22, col_, ak, "Medium", anchor="ra")
        if t > 15:
            c.caption(["Dry, plated steel has a friction coefficient around 0.14 to 0.24.",
                       "Oiled or waxed screws: 0.08 or less."], fade(t, 15.0, self.dur, 0.6, 0.8))
        return c.frame()


class Round1(Section):
    """round 1: the joint made slipperier"""
    name, dur = "round1", 42.0
    LEVELS = [(0.10, 2.0), (0.06, 15.5), (0.03, 29.0)]
    SEG = 13.0

    def frame(self, t):
        c = Canvas()
        lev = 0
        for k, (mu, t0) in enumerate(self.LEVELS):
            if t >= t0 - 1.0:
                lev = k
        mu, t0 = self.LEVELS[lev]
        a = fade(t, t0 - 1.0, t0 + self.SEG - 0.4, 0.5, 0.5) if lev < 2 else fade(t, t0 - 1.0, self.dur, 0.5, 0.8)
        if t < 2.0:
            a = 0
        keys = [f"mu{int(mu * 100):02d}_{d}" for d in ORDER]
        c.text((80, 58), "ROUND 1", 26, L.INK_SOFT, fade(t, 0, self.dur, 0.5, 0.8), "SemiBold", spacing=3)
        c.text((80, 92), f"Slippery: friction μ = {mu:.2f}", 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), "push 100 N · bit straight · metal that doesn't yield", 24, L.INK_SOFT, a, "Regular", anchor="ra")
        grid6(c, keys, lambda key: ramp_time(t, t0, 9.0), a=a, top=170)
        if t < 2.0:
            c.title("Round 1: how slippery can it get?", fade(t, 0.0, 2.2, 0.4, 0.4), size=60)
        return c.frame()

    def cues(self):
        out = []
        for mu, t0 in self.LEVELS:
            for d in ORDER:
                k = f"mu{int(mu * 100):02d}_{d}"
                tf = fail_time(k, t0, 9.0)
                if tf is not None:
                    out.append(fail_cue(k, tf))
        return out


def chart_axes(c, box, xr, yr, xlabel, ylabel, a=1.0, xticks=(), yticks=()):
    """plain axes in box (x0, y0, x1, y1); returns a mapper (x, y) -> screen"""
    x0, y0, x1, y1 = box
    c.line([(x0, y1), (x1, y1)], L.INK_DIM, a, 2)
    c.line([(x0, y0), (x0, y1)], L.INK_DIM, a, 2)

    def m(x, y):
        return (x0 + (x - xr[0]) / (xr[1] - xr[0]) * (x1 - x0), y1 - (y - yr[0]) / (yr[1] - yr[0]) * (y1 - y0))
    for xt in xticks:
        p = m(xt, yr[0])
        c.line([p, (p[0], p[1] + 10)], L.INK_DIM, a, 2)
        c.text((p[0], p[1] + 16), f"{xt:g}", 22, L.INK_SOFT, a, "Regular", anchor="ma")
    for yt in yticks:
        p = m(xr[0], yt)
        c.line([p, (p[0] - 10, p[1])], L.INK_DIM, a, 2)
        c.text((p[0] - 16, p[1]), f"{yt:g}", 22, L.INK_SOFT, a, "Regular", anchor="rm")
    c.text(((x0 + x1) / 2, y1 + 56), xlabel, 24, L.INK_SOFT, a, "Medium", anchor="ma")
    c.text((x0 - 10, y0 - 40), ylabel, 24, L.INK_SOFT, a, "Medium", anchor="la")
    return m


class Rig(Section):
    """how the simulated test works, and the check against the textbook"""
    name, dur = "rig", 30.0
    KEY = "mu10_phillips"

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        # left: the axial cutaway of a seated bit, the twist starting
        ts = ramp_time(t, 3.0, 14.0, 6.0)
        js, r = V.run(self.KEY)
        img = V.cutaway(self.KEY, ts, 760, 620, span=1.5, axial=True)
        c.flush()
        arr = np.asarray(c.base).copy()
        y0, x0 = 150, 110
        arr[y0:y0 + 620, x0:x0 + 760, :3] = (arr[y0:y0 + 620, x0:x0 + 760, :3] * (1 - a) + img * a).astype(np.uint8)
        c.base = Image.fromarray(arr, "RGBA")
        c.rect((x0, y0, x0 + 760, y0 + 620), None, a, outline=(60, 62, 66), width=2)
        c.text((x0, y0 - 52), "Phillips PH2, cut through the axis", 30, L.DRIVE_COL["phillips"], a, "SemiBold")
        rd = V.readings(self.KEY, ts)
        c.arrow((x0 + 380, y0 - 4 + 30), (x0 + 380, y0 + 90), L.PUSH, a * fade(t, 1.0, self.dur), 12, 28)
        c.text((x0 + 404, y0 + 40), "100 N push", 26, L.PUSH, a * fade(t, 1.0, self.dur), "SemiBold")
        c.meter(x0 + 20, y0 + 650, "TWIST", rd["T"], "N·m", rd["T"] / 10, L.TWIST, a, w=330)
        c.meter(x0 + 410, y0 + 650, "BIT RISE", max(rd["rise"], 0) * 1000, "µm", rd["rise"] / 0.5, L.FAIL, a, w=330, fmt="{:.0f}")
        # right: what the rig is
        lines = [(0.5, "The screw is clamped: it can't turn."),
                 (3.0, "The bit is pushed in with a steady 100 N,"),
                 (3.0, "about the weight of 10 kg."),
                 (6.0, "It is twisted through a spring, harder and harder."),
                 (9.5, "220,000 points on the bit feel the metal."),
                 (12.5, "Friction can stick and slip."),
                 (15.5, "Nothing is animated by hand:"),
                 (15.5, "if the bit climbs out, the forces did it.")]
        yy = 170
        for k, (tk, s) in enumerate(lines):
            ak = a * smooth((t - tk) / 0.6)
            col = L.INK if k not in (2,) else L.INK_SOFT
            c.text((960, yy), s, 34 if k != 2 else 28, col, ak, "Medium" if k != 2 else "Regular")
            yy += 58 if k not in (1, 5) else 44
        # the check against the textbook
        if t > 19.0:
            u = a * smooth((t - 19.0) / 0.8)
            c.rect((940, 610, 1830, 1000), (10, 11, 13), 0.9 * u, r=14)
            c.text((970, 630), "Check: walls tilted 15°, the textbook formula vs the simulation", 24, L.INK, u, "SemiBold")
            val = json.load(open(os.path.join(HERE, "out", "validation_flank15.json")))
            m = chart_axes(c, (1040, 700, 1780, 880), (0.0, 0.17), (0.0, 2.6), "friction μ (push 100 N)",
                           "twist at cam-out, N·m", u, xticks=(0.05, 0.10, 0.15), yticks=(1, 2))
            # inclined-plane law with the contact radius fitted to the mu = 0.15 run
            r_eff = 2.199 * math.tan(math.radians(15) - math.atan(0.15)) / 0.1
            xs = np.linspace(0.0, 0.16, 50)
            pts = [m(x, 0.1 * r_eff / math.tan(math.radians(15) - math.atan(x))) for x in xs]
            c.line(pts, L.INK_SOFT, u, 3)
            for v in val:
                if v["F"] == 100:
                    p = m(v["mu"], v["Tmax"])
                    c.circle(p, 9, L.TWIST, u)
            c.text((1780, 972), "line: the incline law, twist = push × radius ÷ tan(lean − friction angle), radius fitted to one dot",
                   19, L.INK_SOFT, u, "Regular", anchor="ra")
            c.text((1780, 652), "dots: the simulation, within 4% of the line", 20, L.TWIST, u, "Medium", anchor="ra")
        return c.frame()


class TileRound(Section):
    """a round: six panels, the twist climbing to 10 N m"""
    name, dur = "tileround", 20.0
    keys = []
    heading, sub, tag = "", "", ""
    replay = False
    T_mark = None
    zwin = (-1.5, 0.4)

    def __init__(self):
        self.reps = [V.Replayer(k) for k in self.keys] if self.replay else None

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), self.tag, 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), self.heading, 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), self.sub, 24, L.INK_SOFT, a, "Regular", anchor="ra")
        grid6(c, self.keys, lambda key: ramp_time(t, 1.5, self.dur - 5.0), a=a, top=170, replays=self.reps, zwin=self.zwin)
        self.extra(c, t, a)
        return c.frame()

    def extra(self, c, t, a):
        pass

    def cues(self):
        out = []
        for k in self.keys:
            tf = fail_time(k, 1.5, self.dur - 5.0)
            if tf is not None and tf < self.dur:
                out.append(fail_cue(k, tf))
        return out


class Crush(TileRound):
    name, dur = "crush", 26.0
    keys = [f"crush_{d}" for d in ORDER]
    tag = "ROUND 2"
    heading = "Real steel: where does the metal give?"
    sub = "property class 4.8 screw · dry μ 0.18 · push 100 N · red: metal pushed aside"
    replay = True


class CrushChart(Section):
    """how much metal each bit pushed aside by the time the screw itself would snap"""
    name, dur = "crushchart", 12.0
    prefix = "crush"
    title = "Metal pushed aside by 6.3 N·m, bit straight"

    def frame(self, t):
        import analysis as A
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((W / 2, 110), self.title, 48, L.INK, a, "SemiBold", anchor="mm")
        c.text((W / 2, 168), "the twist at which a 4.8 mm tapping screw may snap (ISO 2702)", 26, L.INK_SOFT, a, "Regular",
               anchor="mm")
        vals = {d: A.moved_volume(f"{self.prefix}_{d}", A.SCREW_BREAKS) for d in ORDER}
        failed = {d: res(f"{self.prefix}_{d}") for d in ORDER}
        failed = {d: r_ for d, r_ in failed.items() if r_["outcome"] != "held"}
        held = [d for d in ORDER if d not in failed]
        order = sorted(held, key=lambda d: vals[d]) + [d for d in ORDER if d in failed]
        vmax = max(vals[d] for d in held)
        for k, d in enumerate(order):
            ak = a * smooth((t - 1.0 - k * 0.4) / 0.6)
            y = 270 + k * 112
            grow = smooth((t - 1.0 - k * 0.4) / 1.0)
            c.text((520, y + 30), V.NAMES[d], 40, L.DRIVE_COL[d], ak, "SemiBold", anchor="rm")
            if d in failed:
                w = 1000 * grow
                c.rect((560, y, 560 + max(w, 6), y + 60), (120, 40, 40), ak, r=8)
                c.text((580, y + 30), f"gave way at {failed[d]['T_fail']:.1f} N·m", 32, L.FAIL, ak * grow, "SemiBold",
                       anchor="lm")
                continue
            w = 1000 * (vals[d] / vmax) * grow
            c.rect((560, y, 560 + max(w, 6), y + 60), L.DRIVE_COL[d], ak, r=8)
            s = f"{vals[d] * 1e3:.1f}" if vals[d] * 1e3 >= 1 else f"{vals[d] * 1e3:.2f}"
            c.text((560 + max(w, 6) + 20, y + 30), s, 34, L.INK, ak, "SemiBold", anchor="lm")
        c.text((1560, 950), "thousandths of a mm³", 24, L.INK_SOFT, a, "Regular", anchor="ra")
        return c.frame()

    def cues(self):
        return [(1.0 + k * 0.4, "tick", {"vel": 0.7}) for k in range(6)]


class WobbleChart(CrushChart):
    name = "wobblechart"
    prefix = "tilt6"
    title = "Metal pushed aside by 6.3 N·m, bit 6° off"


class Wobble(TileRound):
    name, dur = "wobble", 24.0
    keys = [f"tilt6_{d}" for d in ORDER]
    tag = "ROUND 3"
    heading = "Wobble: the bit 6° off the screw's axis"
    sub = "drywall pros average 6.4° at worst (Adler 1998) · 4.8 steel · dry · push 100 N"
    replay = True
    zwin = (-1.1, 1.3)


def outcome_text(key):
    js = res(key)
    if js["outcome"] == "cam-out":
        return f"cammed out at {js['T_fail']:.1f} N·m", L.FAIL
    if js["outcome"] == "stripped":
        return f"stripped at {js['T_fail']:.1f} N·m", L.FAIL
    if js["outcome"] == "gave way":
        if js["T_fail"] < 0.3:
            return "couldn't seat: no grip at all", L.FAIL
        return f"gave way at {js['T_fail']:.1f} N·m", L.FAIL
    return f"held to {js['T_peak']:.1f} N·m", L.HOLD


class BigTest(Section):
    """one test of the winner, large: the unrolled cutaway, a section through the axis, and the readouts"""
    name, dur = "bigtest", 14.0
    key = ""
    tag, heading, sub = "BREAKING THE WINNER", "", ""
    lines = []
    Tmax = 10.0
    replay = False

    def __init__(self):
        self.rep = V.Replayer(self.key) if self.replay else None
        self.rep2 = V.Replayer(self.key) if self.replay else None

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), self.tag, 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), self.heading, 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), self.sub, 24, L.INK_SOFT, a, "Regular", anchor="ra")
        js, r = V.run(self.key)
        ts = ramp_time(t, 1.5, self.dur - 4.5, self.Tmax)
        te = min(ts, r["t"][-1])
        img = V.cutaway(self.key, te, 1100, 600, span=2.2, replay=self.rep)
        img2 = V.cutaway(self.key, te, 560, 600, span=1.6, axial=True, replay=self.rep2)
        c.flush()
        arr = np.asarray(c.base).copy()
        for (x0, y0, im) in ((80, 170, img), (1240, 170, img2)):
            hh, ww = im.shape[:2]
            arr[y0:y0 + hh, x0:x0 + ww, :3] = (arr[y0:y0 + hh, x0:x0 + ww, :3] * (1 - a) + im * a).astype(np.uint8)
        c.base = Image.fromarray(arr, "RGBA")
        c.rect((80, 170, 1180, 770), None, a, outline=(60, 62, 66), width=2)
        c.rect((1240, 170, 1800, 770), None, a, outline=(60, 62, 66), width=2)
        c.text((90, 780), "unrolled: across is the way it turns", 20, L.INK_SOFT, a, "Regular")
        c.text((1250, 780), "cut through the axis", 20, L.INK_SOFT, a, "Regular")
        rd = V.readings(self.key, ts)
        c.meter(100, 830, "TWIST", rd["T"], "N·m", rd["T"] / self.Tmax, L.TWIST, a, w=360)
        c.meter(560, 830, "BIT RISE", max(rd["rise"], 0) * 1000, "µm", rd["rise"] / 0.5, L.FAIL, a, w=360, fmt="{:.0f}")
        if rd["failed"]:
            tag = {"cam-out": "CAM-OUT", "stripped": "STRIPPED"}.get(rd["outcome"], "GAVE WAY")
            c.label((630, 470), tag, a, 64, L.FAIL, anchor="mm", weight="Bold", box=True)
        elif ts >= r["t"][-1] - 1e-4 and t > self.dur - 4.0:
            c.label((630, 470), "HOLDS", a * smooth((t - self.dur + 4.0) / 0.4), 64, L.HOLD, anchor="mm", weight="Bold", box=True)
        # the story, right of the meters
        yy = 840
        for tk, s, col in self.lines:
            if s == "@result":
                s, col = outcome_text(self.key)
            ak = a * smooth((t - tk) / 0.5)
            c.text((1040, yy), s, 32, col or L.INK, ak, "Medium")
            yy += 50
        return c.frame()

    def cues(self):
        out = [(1.5, "whir", {"ct": [0, self.dur - 4.5], "cT": [0, self.Tmax], "Tfull": max(self.Tmax, 10), "vel": 0.5})]
        tf = fail_time(self.key, 1.5, self.dur - 4.5, self.Tmax)
        if tf is not None:
            out.append(fail_cue(self.key, tf))
        return out


def bigtest(name_, key_, heading_, sub_, lines_, dur_=14.0, Tmax_=10.0, replay_=True):
    return type(name_, (BigTest,), dict(name=name_, key=key_, heading=heading_, sub=sub_, lines=lines_, dur=dur_,
                                        Tmax=Tmax_, replay=replay_))


NoPush = bigtest("x_nopush", "x_nopush_oil", "No push at all, and greased (μ 0.03)", "Torx T25 · push 0 N · rigid metal",
                 [(2.0, "Upright walls make no lift to fight.", None), (9.5, "@result", None)], replay_=False)
Worn = bigtest("x_worn", "x_worn", "A worn bit: 0.08 mm thinner all round", "Torx T25 · 4.8 steel · dry · push 100 N",
               [(2.0, "It turns further before it bites,", None), (4.0, "and bites on the lobes' tips.", None),
                (9.5, "@result", None)])
Destruct = bigtest("x_destruct", "x_destruct", "Hard steel, to destruction", "Torx T25 · class 8.8 steel · dry · push 100 N",
                   [(2.0, "The screw itself would snap first, at 6 to 10 N·m,", None),
                    (4.5, "and a T25 bit is only tested to 19 N·m.", None), (11.0, "@result", None),
                    (13.0, "(in this steel, real teeth would shear off near 20 N·m)", L.INK_SOFT)], dur_=18.0, Tmax_=20.0)


class MultiCues:
    Tmax = 10.0

    def cues(self):
        out = []
        for k in self.keys:
            tf = fail_time(k, 1.5, self.dur - 5.0, self.Tmax)
            if tf is not None and tf < self.dur:
                out.append(fail_cue(k, tf))
        return out


class TiltSweep(MultiCues, Section):
    """Torx tilted further and further"""
    name, dur = "x_tilt", 20.0
    keys = ["tilt6_torx", "x_tilt8", "tilt10_torx", "x_tilt15"]
    angles = [6, 8, 10, 15]

    def __init__(self):
        self.reps = [V.Replayer(k) for k in self.keys]

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "BREAKING THE WINNER", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "Tilt it further", 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), "Torx T25 · 4.8 steel · dry · push 100 N", 24, L.INK_SOFT, a, "Regular", anchor="ra")
        tw, th = 400, 560
        for k, key in enumerate(self.keys):
            x0 = 80 + k * (tw + 40)
            V.tile(c, key, ramp_time(t, 1.5, self.dur - 5.0), (x0, 170, x0 + tw, 170 + th), label=f"{self.angles[k]}° off",
                   a=a, replay=self.reps[k], zwin=(-1.3, 2.2))
        if t > self.dur - 4.5:
            res_ = [res(k) for k in self.keys]
            fails = [ang for ang, r_ in zip(self.angles, res_) if r_["outcome"] != "held"]
            held = [g for g, r_ in zip(self.angles, res_) if r_["outcome"] == "held"]
            if fails:
                last = max([g for g in held if g < min(fails)], default=None)
                s = (f"It held at {last}° off. At {min(fails)}° the bit can't sit in the recess at all."
                     if last else f"It let go at {min(fails)}°.")
            else:
                s = "It held at every angle we tried."
            ph = res("tilt10_phillips")
            sub = (f"Phillips, whose cone is built to sit at an angle, held at 10° (to {ph['T_peak']:.1f} N·m, dry)."
                   if ph["outcome"] == "held" else None)
            c.caption([s], fade(t, self.dur - 4.5, self.dur, 0.5, 0.8), sub=sub)
        return c.frame()


class SoftMetal(MultiCues, Section):
    name, dur = "x_soft", 18.0
    Tmax = 20.0
    keys = ["x_brass", "x_aluminium"]
    labels = ["Brass screw", "Aluminium screw"]

    def __init__(self):
        self.reps = [V.Replayer(k) for k in self.keys]

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "BREAKING THE WINNER", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "Soft metal: brass and aluminium", 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), "Torx T25 · dry · push 100 N · twist to 20 N·m", 24, L.INK_SOFT, a, "Regular", anchor="ra")
        tw, th = 860, 560
        for k, key in enumerate(self.keys):
            x0 = 80 + k * (tw + 40)
            V.tile(c, key, ramp_time(t, 1.5, self.dur - 5.0, 20.0), (x0, 170, x0 + tw, 170 + th), label=self.labels[k],
                   a=a, replay=self.reps[k])
        if t > self.dur - 4.5:
            s = [f"{lab}: {outcome_text(k)[0]}" for lab, k in zip(self.labels, self.keys)]
            c.caption(s, fade(t, self.dur - 4.5, self.dur, 0.5, 0.8),
                      sub="Our metal dents where the bit presses, but whole lobes can't shear off: real soft screws strip sooner.")
        return c.frame()


class Worst(MultiCues, Section):
    """the worst day, Phillips beside Torx"""
    name, dur = "worst", 20.0
    keys = ["worst_phillips", "worst_torx"]

    def __init__(self):
        self.reps = [V.Replayer(k) for k in self.keys]

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "THE WORST DAY", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "Oily (μ 0.08), light push (30 N), 10° wobble, worn bit, soft steel", 40, L.INK, a, "SemiBold")
        tw, th = 860, 560
        for k, key in enumerate(self.keys):
            x0 = 80 + k * (tw + 40)
            V.tile(c, key, ramp_time(t, 1.5, self.dur - 5.0), (x0, 170, x0 + tw, 170 + th), a=a, replay=self.reps[k])
        if t > self.dur - 4.5:
            s = [f"{V.NAMES[res(k)['drive']]}: {outcome_text(k)[0]}" for k in self.keys]
            c.caption(s, fade(t, self.dur - 4.5, self.dur, 0.5, 0.8),
                      sub="A worn bit has more play, so this Torx bit can sit at 10° where a new one couldn't.")
        return c.frame()


SECTIONS_MORE = {"x_nopush": NoPush, "x_worn": Worn, "x_destruct": Destruct, "x_tilt": TiltSweep, "x_soft": SoftMetal,
                 "worst": Worst}
SECTIONS = {"why": Why, "leans": Leans, "round1": Round1, "rig": Rig, "crush": Crush, "crushchart": CrushChart,
            "wobble": Wobble, "wobblechart": WobbleChart}

class Open(Section):
    """cold open: a Phillips bit climbing out (Cycles plates), then the title"""
    name, dur = "open", 15.0
    KEY = "open_phillips"

    def frame(self, t):
        n = 300
        i = min(int(t * FPS), n - 1)
        fr = plate_frame("open", i)
        m = plate_meta("open").get(str(i), {})
        js = res(self.KEY)
        c = Canvas(fr)
        a_hud = fade(t, 0.8, 11.0, 0.6, 0.6)
        T = m.get("T", 0.0)
        rise = m.get("lift", 0.0) - (js["seat"] or 0.0)
        c.meter(80, 70, "TWIST", max(T, 0), "N·m", max(T, 0) / 6.0, L.TWIST, a_hud, w=360)
        c.meter(80, 200, "BIT RISE", max(rise, 0) * 1000, "µm", rise / 0.5, L.FAIL, a_hud, w=360, fmt="{:.0f}")
        failed = m.get("ts", 0) >= js["t_fail"]
        if failed:
            c.label((W - 120, 110), "CAM-OUT", a_hud, 54, L.FAIL, anchor="ra", weight="Bold", box=True)
        c.caption(["Twist a Phillips bit hard enough..."], fade(t, 2.0, 6.0))
        c.caption(["...and it climbs out of the screw. That's cam-out."], fade(t, 7.0, 10.8))
        if t > 10.6:
            u = smooth((t - 10.6) / 0.8)
            fr2 = L.blackout(c.frame(), 0.72 * u)
            c = Canvas(fr2)
            c.title("CAM-OUT", fade(t, 10.9, self.dur, 0.6, 0.6), y=470, size=150,
                    sub="Six screw heads. One simulated test rig. Which one holds?", sub_size=40)
        return c.frame()


class Lineup(Section):
    name, dur = "lineup", 14.0

    def frame(self, t):
        i = min(int(t * FPS), 14 * FPS - 1)
        i0 = i - i % 2
        i1 = min(i0 + 2, 14 * FPS - 1)
        fr = L.mix(plate_frame("lineup", i0), plate_frame("lineup", i1), (i - i0) / max(i1 - i0, 1))
        m = plate_meta("lineup").get(str(i0), {})
        m1 = plate_meta("lineup").get(str(i1), m)
        w_ = (i - i0) / max(i1 - i0, 1)
        c = Canvas(fr)
        for k, d in enumerate(ORDER):
            if "labels" not in m:
                break
            u0, v0, _ = m["labels"][d]
            u1, v1, _ = m1.get("labels", m["labels"])[d]
            u, v = u0 + (u1 - u0) * w_, v0 + (v1 - v0) * w_
            ak = fade(t, 2.0 + k * 0.6, self.dur, 0.6, 0.6)
            x, y = u * W, v * H + 36
            c.text((x, y), V.NAMES[d], 34, L.DRIVE_COL[d], ak, "SemiBold", anchor="ma")
            c.text((x, y + 44), f"{V.SIZES[d]} · {YEARS[d]}", 22, L.INK_SOFT, ak, "Regular", anchor="ma")
        c.caption(["The same screw size, six ways to turn it."], fade(t, 1.0, 6.5))
        c.caption(["Every recess and bit is built to its standard's dimensions."], fade(t, 7.0, 13.4))
        return c.frame()


def _tick(c, xy, ok, a, size=34):
    x, y = xy
    if ok:
        c.line([(x - 12, y), (x - 3, y + 10), (x + 14, y - 12)], L.HOLD, a, 6)
    else:
        c.line([(x - 11, y - 11), (x + 11, y + 11)], L.FAIL, a, 6)
        c.line([(x - 11, y + 11), (x + 11, y - 11)], L.FAIL, a, 6)


class Score(Section):
    """every drive, every round"""
    name, dur = "score", 20.0
    H1, H2, SUB = "ROUND 1: CAM-OUT WHEN SLIPPERY", "ROUNDS 2-3: METAL MOVED BY 6.3 N·m", None
    Y0, TITLE_Y = 210, 70

    def frame(self, t):
        import analysis as A
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((W / 2, self.TITLE_Y), "The scoreboard", 48, L.INK, a, "SemiBold", anchor="mm")
        cols = [("μ 0.10", 560), ("μ 0.06", 700), ("μ 0.03", 840), ("straight", 1120), ("6° off", 1460)]
        y0 = self.Y0
        c.text((700, y0 - 82), self.H1, 20, L.INK_SOFT, a, "SemiBold", anchor="ma", spacing=2)
        if self.SUB:
            c.text((W / 2, self.TITLE_Y + 50), self.SUB, 26, L.INK_SOFT, a, "Regular", anchor="mm")
        c.text((1290, y0 - 82), self.H2, 20, L.INK_SOFT, a, "SemiBold", anchor="ma", spacing=2)
        for s, x in cols:
            c.text((x, y0 - 40), s, 26, L.INK_SOFT, a, "Medium", anchor="ma")
        for k, d in enumerate(ORDER):
            ak = a * smooth((t - 0.8 - k * 0.35) / 0.5)
            y = y0 + k * 122
            c.rect((150, y - 12, 1770, y + 100), (24, 25, 28), 0.7 * ak, r=12)
            c.text((190, y + 44), V.NAMES[d], 40, L.DRIVE_COL[d], ak, "SemiBold", anchor="lm")
            for (lab, x), mk in zip(cols[:3], ("mu10", "mu06", "mu03")):
                try:
                    r_ = res(f"{mk}_{d}")
                except FileNotFoundError:
                    continue
                ok = r_["outcome"] == "held"
                _tick(c, (x, y + 36), ok, ak)
                if not ok:
                    c.text((x, y + 66), f"{r_['T_fail']:.1f} N·m", 20, L.FAIL, ak, "Regular", anchor="ma")
            for pre, x in (("crush", 1120), ("tilt6", 1460)):
                try:
                    r_ = res(f"{pre}_{d}")
                except FileNotFoundError:
                    continue
                mv = A.moved_volume(f"{pre}_{d}", A.SCREW_BREAKS) * 1e3
                if r_["outcome"] == "held":
                    c.text((x, y + 44), f"{mv:.1f}" if mv >= 1 else f"{mv:.2f}", 36, L.INK, ak, "SemiBold", anchor="mm")
                else:
                    c.text((x, y + 30), "gave way", 30, L.FAIL, ak, "SemiBold", anchor="mm")
                    c.text((x, y + 66), f"at {r_['T_fail']:.1f} N·m", 20, L.FAIL, ak, "Regular", anchor="ma")
        c.text((1770, y0 + 750), "metal moved in thousandths of a mm³", 22, L.INK_SOFT, a, "Regular", anchor="ra")
        return c.frame()


def _open_cues(self):
    meta = plate_meta("open")
    js = res(self.KEY)
    tf = None
    for i in range(300):
        m = meta.get(str(i))
        if m and m.get("ts", 0) >= js["t_fail"]:
            tf = i / FPS
            break
    out = [(1.5, "whir", {"ct": [0, (tf or 7.0) - 1.5], "cT": [0, js["T_fail"] or 5], "Tfull": 6.0, "vel": 0.6})]
    if tf:
        out += [(tf, "clack", {"vel": 1.0}), (tf + 0.12, "chatter", {"dur": 0.7, "rate": 16, "vel": 0.6})]
    return out


Open.cues = _open_cues


def _score_cues(self):
    return [(0.8 + k * 0.35, "tick", {"vel": 0.7}) for k in range(6)]


Score.cues = _score_cues
class Winner(Section):
    """the winner (Cycles plates of the Torx run in 4.8 steel)"""
    name, dur = "winner", 8.0
    KEY = "crush_torx"

    def frame(self, t):
        i = min(int(t * FPS), 179)
        fr = plate_frame("winner", i)
        m = plate_meta("winner").get(str(i), {})
        c = Canvas(fr)
        a = fade(t, 0.3, self.dur, 0.5, 0.6)
        c.meter(80, 70, "TWIST", max(m.get("T", 0), 0), "N·m", m.get("T", 0) / 10, L.TWIST, a, w=360)
        js = res(self.KEY)
        rise = m.get("lift", 0) - (js["seat"] or 0)
        c.meter(80, 200, "BIT RISE", max(rise, 0) * 1000, "µm", rise / 0.5, L.FAIL, a, w=360, fmt="{:.0f}")
        c.text((W - 90, 80), "WINNER", 30, L.INK_SOFT, fade(t, 1.0, self.dur), "SemiBold", anchor="ra", spacing=4)
        c.text((W - 90, 120), "Torx", 96, L.DRIVE_COL["torx"], fade(t, 1.0, self.dur), "Display", anchor="ra")
        c.caption(["Upright walls, and the load shared by six lobes."], fade(t, 2.0, self.dur - 0.3))
        return c.frame()


class Verdict(Section):
    name, dur = "verdict", 26.0

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 1.2)
        c.text((W / 2, 120), "So which screw head is best?", 54, L.INK, a, "SemiBold", anchor="mm")
        rows = VERDICT_ROWS()
        y = 200
        for k, (d, head, line) in enumerate(rows):
            ak = a * smooth((t - 1.5 - k * 2.2) / 0.6)
            c.text((180, y), V.NAMES[d], 40, L.DRIVE_COL[d], ak, "SemiBold")
            c.text((470, y + 2), head, 34, L.INK, ak, "SemiBold")
            c.text((470, y + 48), line, 26, L.INK_SOFT, ak, "Regular")
            y += 108
        if t > 17.5:
            c.caption(["Whatever the head: the right size bit, a firm straight push, and a fresh bit."],
                      fade(t, 17.5, self.dur, 0.6, 1.0))
        return c.frame()


def VERDICT_ROWS():
    """the verdict lines; the numbers are read from the runs"""
    import analysis as A
    mv = lambda k: A.moved_volume(k, A.SCREW_BREAKS) * 1e3
    tw = mv("tilt6_torx")
    return [
        ("torx", "Best overall",
         "Never climbed out, greased or tilted up to 8°, and dented less than hex, the only other that never slipped."),
        ("square", "Strongest when straight",
         "Moved almost no metal: the taper wedges the bit in tight. Slips only when greased."),
        ("hex", "Never climbed out", f"But tilted 6°, its corners moved {mv('tilt6_hex') / tw:.1f}x as much metal as Torx."),
        ("pozidriv", "Fixed Phillips's lean",
         f"Held even greased, but gave way at {res('tilt6_pozidriv')['T_fail']:.1f} N·m when tilted 6°."),
        ("slotted", "Stubborn here", "Held until greased. Real slotted drivers slide out sideways; our hand held it centred."),
        ("phillips", "Needs friction",
         f"Climbed out once oily (μ 0.06, at {res('mu06_phillips')['T_fail']:.1f} N·m) and moved the most metal."),
    ]


SECTIONS_MORE.update({"winner": Winner, "verdict": Verdict})
SECTIONS_MORE.update({"open": Open, "lineup": Lineup, "score": Score})
SECTIONS.update(SECTIONS_MORE)

if __name__ == "__main__":
    s = SECTIONS[sys.argv[1]]()
    if len(sys.argv) > 2:
        for x in sys.argv[2:]:
            s.render(still=float(x))
    else:
        s.render()
