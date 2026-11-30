"""Cam-out, second cut: realistic Blender shots, cutaways that show the math, the corners explained, a race
of all six, what each costs to make, and why Canada uses Robertson.

    python film2.py NAME [still times...]

The v1 sections that carry over (charts, scoreboard) are imported from film.py.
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

PLATES = os.path.join(HERE, "out", "plates")
STILLS = os.path.join(HERE, "out", "stills")
ORDER = ["slotted", "phillips", "pozidriv", "square", "hex", "torx"]
RACE = dict(mu=0.03, tilt=6, F=100)


def res(key):
    return V.run(key)[0]


@functools.lru_cache(None)
def meta(shot):
    p = os.path.join(PLATES, shot, "meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def blended(shot, t, n, every=2):
    """the plate at film time t for a shot rendered on every `every`-th frame, blended between them"""
    i = min(int(t * FPS), n - 1)
    i0 = i - i % every
    i1 = min(i0 + every, n - 1)
    a = L.plate_frame(shot, i0) if False else F1.plate_frame(shot, i0)
    if i1 == i0 or i == i0:
        return a, i0, i1, 0.0
    b = F1.plate_frame(shot, i1)
    w = (i - i0) / (i1 - i0)
    return L.mix(a, b, w), i0, i1, w


def lerp_meta(shot, i0, i1, w):
    m0 = meta(shot).get(str(i0), {})
    m1 = meta(shot).get(str(i1), m0)
    return m0, m1, w


@functools.lru_cache(None)
def still(name):
    im = cv2.imread(os.path.join(STILLS, name + ".png"), cv2.IMREAD_COLOR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im is not None else None


@functools.lru_cache(None)
def still_meta(name):
    p = os.path.join(STILLS, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else {}


def kenburns(img, t, dur, z0=1.0, z1=1.08, c0=(0.5, 0.5), c1=(0.5, 0.5), size=(W, H)):
    """a slow push into a still: crop and scale (img at least the frame's size)"""
    u = ease(t / dur)
    z = z0 + (z1 - z0) * u
    cx = c0[0] + (c1[0] - c0[0]) * u
    cy = c0[1] + (c1[1] - c0[1]) * u
    h0, w0 = img.shape[:2]
    cw, ch = w0 / z, h0 / z
    x0 = min(max(cx * w0 - cw / 2, 0), w0 - cw)
    y0 = min(max(cy * h0 - ch / 2, 0), h0 - ch)
    M = np.array([[size[0] / cw, 0, -x0 * size[0] / cw], [0, size[1] / ch, -y0 * size[1] / ch]], np.float32)
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_LANCZOS4), (x0, y0, cw, ch)


def to_frame(pt, crop, src, size=(W, H)):
    """a point in a still's pixel space -> the Ken Burns frame"""
    x0, y0, cw, ch = crop
    return ((pt[0] * src[0] - x0) * size[0] / cw, (pt[1] * src[1] - y0) * size[1] / ch)


class Section(L.Section):
    pass


# ================================================================== the race
class Race(Section):
    """all six screws in a plank, twisted together harder and harder; one by one they let go"""
    name = "race"
    N = 870                       # frames in the plates (60 still + 720 climbing + 90 hold)
    dur = N / FPS

    def frame(self, t):
        fr, i0, i1, w = blended("race", t, self.N)
        c = Canvas(L.vignette(fr, 0.25))
        m0, m1, w = lerp_meta("race", i0, i1, w)
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "THE RACE", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "All six, twisted together, harder and harder", 44, L.INK, a, "SemiBold")
        c.text((W - 80, 100), f"greased (μ {RACE['mu']}) · bit {RACE['tilt']}° off · push {RACE['F']} N · 4.8 steel",
               24, L.INK_SOFT, a, "Regular", anchor="ra")
        if not m0:
            return c.frame()
        ts = m0["ts"] + (m1.get("ts", m0["ts"]) - m0["ts"]) * w
        Tapp = max(0.0, (ts - V.T0) * V.RATE)
        c.meter(80, 168, "THE DRIVER WINDS UP", min(Tapp, 15.0), "N·m", Tapp / 15.0, L.TWIST, a, w=460)
        out = []
        for d in ORDER:
            js = res(f"race_{d}")
            if js["outcome"] != "held" and ts >= js["t_fail"]:
                out.append((js["t_fail"], d, js["T_fail"]))
        out.sort(key=lambda x: x[2])                 # ranked by the twist each screw was carrying when it went
        for d in ORDER:
            h0 = m0["drives"][d]["head"]
            h1 = m1.get("drives", m0["drives"])[d]["head"]
            x = (h0[0] + (h1[0] - h0[0]) * w) * W
            y = (h0[1] + (h1[1] - h0[1]) * w) * H + 70
            js = res(f"race_{d}")
            failed = js["outcome"] != "held" and ts >= js["t_fail"]
            col = L.FAIL if failed else L.DRIVE_COL[d]
            c.label((x, y), V.NAMES[d], a, 32, col, anchor="ma", weight="SemiBold", box=True)
            if failed:
                since = (ts - js["t_fail"]) * self.N / (RACE_SIM_SPAN()) / FPS
                flash = max(0.0, 1.0 - since / 0.6)
                tag = "CAM-OUT" if js["outcome"] == "cam-out" else "GAVE WAY"
                c.text((x, y + 58), tag, 28, L.FAIL, a, "Bold", anchor="ma")
                c.text((x, y + 94), f"at {js['T_fail']:.1f} N·m", 24, L.INK, a, "Medium", anchor="ma")
                if flash > 0:
                    c.circle((x, y - 110), 60 + 80 * (1 - flash), None, flash * a, outline=L.FAIL, width=6)
            else:
                T0_ = m0["drives"][d]["T"]
                T1_ = m1.get("drives", m0["drives"])[d]["T"]
                Tn = max(0.0, T0_ + (T1_ - T0_) * w)
                c.text((x, y + 58), f"holding {Tn:.1f} N·m", 24, L.HOLD, a * 0.9, "Medium", anchor="ma")
        # the standings, as they fall
        if out:
            yy = 230
            c.rect((W - 560, yy - 76, W - 50, yy + 44 * len(out) + 6), (10, 11, 13), 0.72 * a, r=14)
            c.text((W - 80, yy - 50), "OUT, BY THE TWIST IT HELD", 22, L.INK_SOFT, a, "SemiBold", anchor="ra", spacing=3)
            for k, (tf, d, Tf) in enumerate(out):
                c.text((W - 80, yy + k * 44), f"{k + 1}. {V.NAMES[d]}  {Tf:.1f} N·m", 30, L.DRIVE_COL[d], a, "SemiBold",
                       anchor="ra")
        if Tapp >= 14.9:
            left = [V.NAMES[d] for d in ORDER if res(f"race_{d}")["outcome"] == "held"]
            if left:
                c.caption([f"Still holding at 15 N·m: {' and '.join(left)}."], fade(t, self.dur - 2.6, self.dur, 0.4, 0.6))
        return c.frame()

    def cues(self):
        out = [(2.0, "whir", {"ct": [0, 24.0], "cT": [0, 15.0], "Tfull": 15.0, "vel": 0.5})]
        span = RACE_SIM_SPAN()
        for d in ORDER:
            js = res(f"race_{d}")
            if js["outcome"] != "held":
                fi = 60 + (js["t_fail"] - 0.042) / span * 720
                out.append((fi / FPS, "clack", {"vel": 1.0, "pan": (ORDER.index(d) - 2.5) / 3}))
                out.append((fi / FPS + 0.1, "chatter", {"dur": 0.5, "rate": 14, "vel": 0.5, "pan": (ORDER.index(d) - 2.5) / 3}))
        return out


def RACE_SIM_SPAN():
    return 15.0 / 40.0 + 0.003


@functools.lru_cache(None)
def force_table():
    p = os.path.join(HERE, "out", "forces.json")
    return json.load(open(p))


class Corners(Section):
    """the corners and edges, for everyone: how many places each bit pushes, how big they are, which way"""
    name, dur = "corners", 46.0
    TW = 330

    def tile_xy(self, k):
        col, row = k % 3, k // 3
        x0 = (W - 3 * self.TW - 2 * 210) / 2 + col * (self.TW + 210)
        return int(x0), int(146 + row * (self.TW + 92))

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        ft = force_table()
        stage = 0 if t < 9 else 1 if t < 22 else 2
        heads = ["Count the places where each bit pushes", "But how big those places are matters more",
                 "And which way they push"]
        c.text((W / 2, 70), heads[stage], 46, L.INK, fade(t, [0, 9, 22][stage], [9, 22, self.dur][stage], 0.5, 0.4) * a,
               "SemiBold", anchor="mm")
        c.text((W / 2, 116), "each screw cut across 0.9 mm below its face, bit twisted to 5 N·m · orange: where they touch",
               22, L.INK_SOFT, a, "Regular", anchor="mm")
        for k, d in enumerate(ORDER):
            img = still(f"corner_{d}")
            if img is None:
                continue
            x0, y0 = self.tile_xy(k)
            tile = cv2.resize(img, (self.TW, self.TW), interpolation=cv2.INTER_AREA)
            ak = a * smooth((t - 0.4 - 0.25 * k) / 0.6)
            c.flush()
            arr = np.asarray(c.base).copy()
            reg = arr[y0:y0 + self.TW, x0:x0 + self.TW, :3].astype(np.float32)
            arr[y0:y0 + self.TW, x0:x0 + self.TW, :3] = (reg * (1 - ak) + tile * ak).astype(np.uint8)
            c.base = Image.fromarray(arr, "RGBA")
            sm = still_meta(f"corner_{d}")
            s = ft[d]
            c.text((x0, y0 + self.TW + 10), V.NAMES[d], 34, L.DRIVE_COL[d], ak, "SemiBold")
            pts = sm.get("patches", [])
            scale = self.TW
            if stage == 0:
                for j, p in enumerate(pts):
                    pj = smooth((t - 1.5 - 0.25 * k - 0.15 * j) / 0.4)
                    px, py = x0 + p["sc"][0] * scale, y0 + p["sc"][1] * scale
                    c.circle((px, py), 16, L.TWIST, ak * pj * 0.9)
                    c.text((px, py), str(j + 1), 20, (20, 20, 20), ak * pj, "Bold", anchor="mm")
                c.text((x0 + self.TW, y0 + self.TW + 8), f"{len(pts)}", 44, L.INK, ak * smooth((t - 3.0 - 0.2 * k) / 0.5),
                       "Display", anchor="ra")
            elif stage == 1:
                u = smooth((t - 9.6 - 0.2 * k) / 0.8)
                c.text((x0 + self.TW, y0 + self.TW + 12), f"{s['area']:.1f} mm²", 30, L.INK, ak * u, "SemiBold", anchor="ra")
                bw = self.TW * min(1.0, s["area"] / 5.0) * u
                c.rect((x0, y0 + self.TW + 56, x0 + max(bw, 4), y0 + self.TW + 64), L.HOLD, ak, r=4)
            else:
                u = smooth((t - 22.6 - 0.2 * k) / 0.8)
                for p in pts:
                    px, py = x0 + p["sc"][0] * scale, y0 + p["sc"][1] * scale
                    tx, ty = x0 + p["sc_t"][0] * scale - px, y0 + p["sc_t"][1] * scale - py
                    rx, ry = x0 + p["sc_r"][0] * scale - px, y0 + p["sc_r"][1] * scale - py
                    nt_, nr_ = math.hypot(tx, ty) + 1e-9, math.hypot(rx, ry) + 1e-9
                    k_ = 0.085 * u                         # px per N, the same for every drive
                    c.arrow((px, py), (px + tx / nt_ * p["turn"] * k_, py + ty / nt_ * p["turn"] * k_), L.TWIST, ak, 6, 16)
                    if p["out"] > 0:
                        c.arrow((px, py), (px + rx / nr_ * p["out"] * k_, py + ry / nr_ * p["out"] * k_), L.FAIL, ak, 6, 16)
                c.text((x0 + self.TW, y0 + self.TW + 12), f"{s['turning_share'] * 100:.0f}% turns", 30,
                       L.HOLD if s["turning_share"] > 0.8 else L.FAIL if s["turning_share"] < 0.5 else L.TWIST, ak * u,
                       "SemiBold", anchor="ra")
        lines = {0: ["Slotted pushes in 2 places, Phillips, Pozidriv and Robertson in 4, hex and Torx in 6."],
                 1: ["Robertson's tapered faces wedge in flat: the most contact, the least pressure.",
                     "Phillips touches on thin edges: the least contact, the most pressure."],
                 2: ["Orange turns the screw. Red pushes outward, trying to split the recess and round its corners.",
                     f"Hex's six corners push out {ft['hex']['outward_N'] / 1000:.1f} kN at 5 N·m; Torx's lobes, "
                     f"{ft['torx']['outward_N'] / 1000:.1f} kN."]}
        t0 = [0, 9, 22][stage]
        t1 = [9, 22, self.dur][stage]
        c.caption(lines[stage], fade(t, t0 + 2.5, t1, 0.5, 0.5) * a, y=1040, size=32)
        return c.frame()


class CutWalls(Section):
    """the real walls, cut square to them: Phillips leans 4.1 degrees and its bit rides up; Torx stands upright"""
    name, dur = "cutwalls", 24.0

    def half(self, c, name, t, t0, x0, title, sub, col, lean, a):
        img = still(name)
        if img is None:
            return
        u = a * smooth((t - t0) / 0.8)
        tw, th = 840, 472
        tile, crop = kenburns(img, t - t0, 12.0, 1.0, 1.10, (0.52, 0.42), (0.52, 0.46), size=(tw, th))
        c.flush()
        arr = np.asarray(c.base).copy()
        y0 = 220
        reg = arr[y0:y0 + th, x0:x0 + tw, :3].astype(np.float32)
        arr[y0:y0 + th, x0:x0 + tw, :3] = (reg * (1 - u) + tile * u).astype(np.uint8)
        c.base = Image.fromarray(arr, "RGBA")
        c.rect((x0, y0, x0 + tw, y0 + th), None, u, outline=(70, 72, 76), width=2)
        c.text((x0, y0 - 64), title, 38, col, u, "SemiBold")
        c.text((x0 + tw, y0 - 58), f"walls lean {lean}", 30, L.INK, u, "SemiBold", anchor="ra")
        c.text((x0, y0 + th + 18), sub, 26, L.INK_SOFT, u, "Regular")

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((W / 2, 80), "The real walls, cut square to where the bit pushes", 44, L.INK, a, "SemiBold", anchor="mm")
        js_p = res("mu06_phillips")
        self.half(c, "why_phillips", t, 0.6, 80, "Phillips", f"oiled (μ 0.06), 6 ms before it climbed out at {js_p['T_fail']:.1f} N·m",
                  L.DRIVE_COL["phillips"], "4.1°", a)
        self.half(c, "why_torx", t, 2.0, 1000, "Torx", "greased (μ 0.03), twisted to 5 N·m and holding",
                  L.DRIVE_COL["torx"], "0°", a)
        c.caption(["Blue is the bit, grey the screw, orange where they press.",
                   "Phillips's wall is tilted just enough for an oiled bit to ride up it. Torx's stands straight."],
                  fade(t, 4.0, self.dur, 0.6, 0.8), size=36)
        return c.frame()


class Rig2(Section):
    """the test, explained over a real cutaway: a Torx screw in oak, cut through its axis"""
    name, dur = "rig2", 30.0

    def frame(self, t):
        img = still("hero")
        if img is None:
            c = Canvas()
            return c.frame()
        fr, crop = kenburns(img, t, self.dur, 1.0, 1.15, (0.40, 0.46), (0.42, 0.42))
        c = Canvas(L.vignette(fr, 0.3))
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        lines = [(0.8, "The screw is driven home in oak and can't turn."),
                 (3.6, "The bit is pushed in with a steady 100 N,"),
                 (3.6, "about the weight of 10 kg."),
                 (7.0, "Then it's twisted, harder and harder."),
                 (10.5, "About 200,000 points on the bit feel the metal."),
                 (13.5, "Friction can stick and slip. Steel can dent."),
                 (17.0, "Nothing is animated by hand:"),
                 (17.0, "if a bit climbs out, the forces did it.")]
        c.rect((60, 70, 900, 560), (10, 11, 13), 0.62 * a, r=16)
        yy = 110
        for k, (tk, s) in enumerate(lines):
            ak = a * smooth((t - tk) / 0.6)
            soft = k == 2
            c.text((96, yy), s, 30 if not soft else 26, L.INK_SOFT if soft else L.INK, ak, "Regular" if soft else "Medium")
            yy += 52 if k not in (1, 6) else 38
        if t > 20.5:
            u = a * smooth((t - 20.5) / 0.8)
            c.rect((60, 600, 900, 1010), (10, 11, 13), 0.86 * u, r=16)
            c.text((96, 628), "Checked against the textbook incline law", 26, L.INK, u, "SemiBold")
            val = json.load(open(os.path.join(HERE, "out", "validation_flank15.json")))
            m = F1.chart_axes(c, (170, 730, 860, 910), (0.0, 0.17), (0.0, 2.6), "friction μ (push 100 N)",
                              "twist at cam-out, N·m", u, xticks=(0.05, 0.10, 0.15), yticks=(1, 2))
            r_eff = 2.199 * math.tan(math.radians(15) - math.atan(0.15)) / 0.1
            xs = np.linspace(0.0, 0.16, 50)
            c.line([m(x, 0.1 * r_eff / math.tan(math.radians(15) - math.atan(x))) for x in xs], L.INK_SOFT, u, 3)
            for v in val:
                if v["F"] == 100:
                    c.circle(m(v["mu"], v["Tmax"]), 9, L.TWIST, u)
            c.text((96, 664), "dots: the simulation · line: the law · within 4%", 20, L.TWIST, u, "Medium")
        return c.frame()


class Breaking(Section):
    """breaking the winner: what we threw at Torx, and the one thing that beat it"""
    name, dur = "breaking", 34.0

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "BREAKING THE WINNER", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "Everything we threw at Torx", 44, L.INK, a, "SemiBold")
        rows = [("No push at all, greased (μ 0.03)", F1.outcome_text("x_nopush_oil")),
                ("A worn bit, 0.08 mm thinner all round", F1.outcome_text("x_worn")),
                ("A brass screw", F1.outcome_text("x_brass")),
                ("An aluminium screw", F1.outcome_text("x_aluminium")),
                ("Hard 8.8 steel, twisted to 20 N·m", F1.outcome_text("x_destruct")),
                ("Tilted 8°", F1.outcome_text("x_tilt8")),
                ("Tilted 10°", ("can't sit in the recess: no grip at all", L.FAIL))]
        for k, (lab, (s, col)) in enumerate(rows):
            ak = a * smooth((t - 1.0 - 1.1 * k) / 0.5) * (1 - smooth((t - 11.2) / 0.8))
            y = 190 + k * 66
            c.text((100, y), lab, 32, L.INK, ak, "Medium")
            c.text((1000, y), s, 32, col, ak, "SemiBold")
        if t > 10.0:
            u = a * smooth((t - 10.0) / 0.8)
            for k, name in enumerate(("tilt8", "tilt10")):
                img = still(name)
                if img is None:
                    continue
                tile = cv2.resize(img, (800, 450), interpolation=cv2.INTER_AREA)
                x0, y0 = 120 + k * 880, 250
                if t < 12.0:
                    continue
                uk = a * smooth((t - 12.0 - 1.5 * k) / 0.8)
                c.flush()
                arr = np.asarray(c.base).copy()
                reg = arr[y0 + 0:y0 + 450, x0:x0 + 800, :3].astype(np.float32)
                arr[y0:y0 + 450, x0:x0 + 800, :3] = (reg * (1 - uk) + tile * uk).astype(np.uint8)
                c.base = Image.fromarray(arr, "RGBA")
                c.label((x0 + 20, y0 + 20), ["8° off: still biting", "10° off: perched on the rim"][k], uk, 30,
                        L.HOLD if k == 0 else L.FAIL, weight="SemiBold", box=True)
        c.caption(["Its upright walls leave no slope to climb, so only tilt beat it:",
                   "past about 8°, the bit can't sit in the recess at all. Keep it straight."],
                  fade(t, 24.0, self.dur, 0.6, 0.8), size=34) if t > 24 else None
        return c.frame()


class Open2(Section):
    """cold open: an oily Phillips bit climbing out of its screw (Cycles), then the title"""
    name, dur = "open2", 14.0
    KEY = "open_phillips"

    def frame(self, t):
        fr, i0, i1, w = blended("open2", t, 300)
        m0, m1, w = lerp_meta("open2", i0, i1, w)
        c = Canvas(L.vignette(fr, 0.3))
        js = res(self.KEY)
        a_hud = fade(t, 0.8, 10.2, 0.6, 0.6)
        T = m0.get("T", 0.0) + (m1.get("T", 0.0) - m0.get("T", 0.0)) * w
        lift = m0.get("lift", 0.0) + (m1.get("lift", 0.0) - m0.get("lift", 0.0)) * w
        rise = lift - (js["seat"] or 0.0)
        c.meter(80, 70, "TWIST", max(T, 0), "N·m", max(T, 0) / 6.0, L.TWIST, a_hud, w=360)
        c.meter(80, 200, "BIT RISE", max(rise, 0) * 1000, "µm", rise / 0.5, L.FAIL, a_hud, w=360, fmt="{:.0f}")
        if m0.get("ts", 0) >= js["t_fail"]:
            c.label((W - 120, 110), "CAM-OUT", a_hud, 54, L.FAIL, anchor="ra", weight="Bold", box=True)
        c.caption(["Twist a Phillips bit hard enough..."], fade(t, 2.0, 6.0))
        c.caption(["...and it climbs out of the screw. That's cam-out."], fade(t, 6.6, 10.2))
        if t > 10.0:
            u = smooth((t - 10.0) / 0.8)
            c = Canvas(L.blackout(c.frame(), 0.7 * u))
            c.title("CAM-OUT", fade(t, 10.3, self.dur, 0.6, 0.6), y=470, size=150,
                    sub="Six screw heads. One physics simulation. Which one holds?", sub_size=40)
        return c.frame()

    def cues(self):
        js = res(self.KEY)
        tf = None
        for i in range(0, 300, 2):
            m = meta("open2").get(str(i))
            if m and m.get("ts", 0) >= js["t_fail"]:
                tf = i / FPS
                break
        out = [(1.5, "whir", {"ct": [0, (tf or 7.0) - 1.5], "cT": [0, js["T_fail"]], "Tfull": 6.0, "vel": 0.6})]
        if tf:
            out += [(tf, "clack", {"vel": 1.0}), (tf + 0.12, "chatter", {"dur": 0.7, "rate": 16, "vel": 0.6})]
        return out


class Lineup2(Section):
    name, dur = "lineup2", 14.0
    YEARS = F1.YEARS

    def frame(self, t):
        fr, i0, i1, w = blended("lineup2", t, 14 * FPS)
        m0, m1, w = lerp_meta("lineup2", i0, i1, w)
        c = Canvas(L.vignette(fr, 0.25))
        if m0:
            for k, d in enumerate(ORDER):
                h0 = m0["drives"][d]["head"]
                h1 = m1.get("drives", m0["drives"])[d]["head"]
                x = (h0[0] + (h1[0] - h0[0]) * w) * W
                y = min((h0[1] + (h1[1] - h0[1]) * w) * H + 64, 905)     # kept clear of the caption
                ak = fade(t, 1.5 + 0.5 * k, self.dur, 0.6, 0.6) * (0.0 if x < 40 or x > W - 40 else 1.0)
                c.label((x, y), V.NAMES[d], ak, 34, L.DRIVE_COL[d], anchor="ma", weight="SemiBold", box=True)
                c.text((x, y + 58), f"{V.SIZES[d]} · {self.YEARS[d]}", 22, L.INK, ak, "Regular", anchor="ma")
        c.caption(["The same #10 wood screw, six ways to turn it."], fade(t, 1.0, 6.6), y=1034, size=38)
        c.caption(["Every recess and bit is built to its standard's dimensions."], fade(t, 7.0, 13.4), y=1034, size=38)
        return c.frame()


class Winner2(Section):
    name, dur = "winner2", 8.0
    KEY = "crush_torx"

    def frame(self, t):
        fr, i0, i1, w = blended("winner2", t, 180)
        m0, m1, w = lerp_meta("winner2", i0, i1, w)
        c = Canvas(L.vignette(fr, 0.3))
        a = fade(t, 0.3, self.dur, 0.5, 0.6)
        T = m0.get("T", 0.0) + (m1.get("T", 0.0) - m0.get("T", 0.0)) * w
        c.meter(80, 70, "TWIST", max(T, 0), "N·m", T / 10, L.TWIST, a, w=360)
        c.text((W - 90, 80), "WINNER", 30, L.INK_SOFT, fade(t, 1.0, self.dur), "SemiBold", anchor="ra", spacing=4)
        c.text((W - 90, 120), "Torx", 96, L.DRIVE_COL["torx"], fade(t, 1.0, self.dur), "Display", anchor="ra")
        c.caption(["Upright walls, and six lobes that push around, not out."], fade(t, 2.0, self.dur - 0.3))
        return c.frame()


class Verdict2(Section):
    name, dur = "verdict2", 26.0

    def rows(self):
        ft = force_table()
        race = sorted([(res(f"race_{d}")["T_fail"] or 99, d) for d in ORDER])
        place = {d: k + 1 for k, (_, d) in enumerate(race)}
        ordn = lambda n: f"{n}{'st' if n == 1 else 'nd' if n == 2 else 'rd' if n == 3 else 'th'}"
        out_at = lambda d: res(f"race_{d}")["T_fail"]
        return [
            ("torx", "Best overall", "Last one standing in the race. Upright walls, lobes that push around. Keep it within 8°."),
            ("square", "Best when straight", f"Most contact, least metal moved. But greased and wobbly it let go "
                                             f"at {out_at('square'):.1f} N·m, the {['', '', 'second-', 'third-', 'fourth-', 'fifth-'][place['square']]}lowest in the race."),
            ("hex", "Strong, but pushes out", f"Its corners push outward {ft['hex']['outward_N'] / 1000:.1f} kN at 5 N·m. "
                                              f"Gave way at {out_at('hex'):.1f} N·m."),
            ("pozidriv", "Phillips, fixed", f"Upright flanks: no climbing when straight. Out at {out_at('pozidriv'):.1f} N·m when wobbled."),
            ("slotted", "Simple", f"Two thin edges and no centring. Out at {out_at('slotted'):.1f} N·m."),
            ("phillips", "First out", f"Walls lean 4.1°, so it needs friction. Out at {out_at('phillips'):.1f} N·m. "
                                      "Not designed to cam out: its patent says so."),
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
            c.caption(["Whatever the head: the right size bit, a firm straight push, and a fresh bit."],
                      fade(t, 16.5, self.dur, 0.6, 1.0))
        return c.frame()


# the sourced facts for the cost and Canada segments (sources in SOURCES.md)
COST = dict(
    punch_lines=[(0.8, "Most screw heads are formed cold: a header upsets the wire into a head..."),
                 (4.6, "...and a punch the shape of the recess strikes it in. One blow, no cutting."),
                 (9.4, "Phillips's 1936 patent: the punch is \"identical in shape\" to the recess and to the driver.")],
    cards=[(15.5, "The punch is the cost",
            ["A Phillips punch has thin fins: it \"wears rapidly\" and has \"a high rate of breakage\" (US 4,202,244).",
             "Torx's punch is stubby, with \"no thin radial fins\": its maker promised a long life (US 3,584,667).",
             "Slots were usually sawn after heading; a slot punch is thin and short-lived (US 2,182,092)."]),
           (24.5, "Why Phillips and Robertson taper",
            ["Punch a square socket with straight walls and the metal \"falls away from the punch\",",
             "so \"the socket walls must be inclined\" (Robertson's own company, US 3,972,083).",
             "The taper that makes them easy to make is the same lean that lets an oily bit climb out."]),
           (33.0, "Who got paid",
            ["Phillips licensed everyone: by the mid-1960s, 160+ US and 80 foreign licensees (Rybczynski).",
             "Torx's maker still licenses its drives to 180+ companies (Camcar). The original Torx patent ran out in 1988.",
             "Torx screws and bits \"may be a little more costly than Phillips\" (Assembly Magazine, 2007)."])])

CANADA = dict(
    pins=[(12.0, -79.87, 43.26, "Hamilton, 1907", "Robertson files his patent", 90, 110),
          (13.0, -79.88, 43.52, "Milton, 1908", "the world's first socket-screw factory", 160, -60),
          (21.0, -83.04, 42.31, "Windsor and Detroit", "Ford's Canadian and US plants", -110, -90)],
    cards=[(10.0, "A square hole, 1907",
            ["Peter L. Robertson cut his hand when a screwdriver slipped out of a slotted screw.",
             "His tapered square socket: patent filed October 1907, granted February 1909 (Canadian patent 116,463).",
             "P. L. Robertson Manufacturing, Milton, Ontario: \"the first firm in the world to produce socket-head screws.\""]),
           (20.0, "Ford wanted control",
            ["Fisher Body and Ford's Windsor plant took about a third of his output;",
             "Ford's Canadian plants were \"reputedly saving as much as $2.60 per car\" (Rybczynski).",
             "Ford wanted \"a big say in how and where the screws would be made\". Robertson refused (Lamb)."]),
           (29.0, "Phillips licensed everyone",
            ["American Screw spent $500,000 on a way to make Phillips screws; GM used them on the 1936 Cadillac.",
             "Phillips licensed screw makers across the US. Robertson kept control, and his screw stayed Canadian.",
             "His last patents ran out by 1930, but by then Canada's trades already used square drive."]),
           (36.5, "Today",
            ["Home Depot, 2002: Robertson screwdrivers were about 55% of screwdriver sales in Canada,",
             "and under 5% in the United States (The Globe and Mail).",
             "In our race, Robertson moved the least metal when straight, and went early when greased."])])


class Cost(Section):
    """what it takes to make each recess: one punch, one blow, and who got paid"""
    name, dur = "cost", 40.0

    def frame(self, t):
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < 14.0:
            fr, i0, i1, w = blended("punch_phillips", min(t, 9.95), 300)
            c = Canvas(L.vignette(fr, 0.3))
            c.text((80, 58), "WHAT IT COSTS TO MAKE", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
            c.text((80, 92), "A recess is punched, not cut", 44, L.INK, a, "SemiBold")
            for k, (tk, s) in enumerate(COST.get("punch_lines", [])):
                c.caption([s], fade(t, tk, tk + 4.2, 0.4, 0.4))
            return c.frame()
        img = still("punches")
        fr, crop = kenburns(img, t - 14.0, self.dur - 14.0, 1.0, 1.06) if img is not None else (np.zeros((H, W, 3), np.uint8), None)
        c = Canvas(L.blackout(L.vignette(fr, 0.3), 0.35 * smooth((t - 18) / 1.0)))
        pm = still_meta("punches")
        for k, d in enumerate(ORDER):
            if d in pm and crop is not None:
                x, y = to_frame(pm[f"{d}_base"], crop, (img.shape[1], img.shape[0]))
                c.label((x, y + 20), V.NAMES[d], a * smooth((t - 14.5 - 0.3 * k) / 0.5), 28, L.DRIVE_COL[d], anchor="ma",
                        weight="SemiBold", box=True)
        cards = COST.get("cards", [])
        for k, (tk, head, body) in enumerate(cards):
            u = fade(t, tk, (cards[k + 1][0] if k + 1 < len(cards) else self.dur) - 0.2, 0.5, 0.4) * a
            if u <= 0:
                continue
            c.rect((140, 120, 1780, 420), (10, 11, 13), 0.86 * u, r=18)
            c.text((190, 160), head, 44, L.INK, u, "SemiBold")
            yy = 236
            for line in body:
                c.text((190, yy), line, 30, L.INK_SOFT, u, "Regular")
                yy += 46
        return c.frame()


class Canada(Section):
    """why Canada uses Robertson"""
    name, dur = "canada", 42.0

    def frame(self, t):
        import canada as CM
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        if t < 8.0:
            img = still("robertson")
            fr, crop = kenburns(img, t, 8.0, 1.0, 1.1, (0.5, 0.5), (0.45, 0.55)) if img is not None else (np.zeros((H, W, 3), np.uint8), None)
            c = Canvas(L.vignette(fr, 0.3))
            c.title("Why Canada uses Robertson", fade(t, 0.6, 8.0, 0.6, 0.5), y=160, size=72)
            return c.frame()
        # the map: all of North America, then in to southern Ontario
        u = ease((t - 8.0) / 6.0)
        view = (-96 + (-80.6 + 96) * u, 52 + (43.9 - 52) * u, 6500 + (1150 - 6500) * u)
        im, to = CM.draw(view, a_ca=0.9, a_us=0.7)
        c = Canvas(np.asarray(im))
        pins = CANADA.get("pins", [])
        for (tk, lon, lat, label, sub, dx, dy) in pins:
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
        cards = CANADA.get("cards", [])
        for k, (tk, head, body) in enumerate(cards):
            uu = fade(t, tk, (cards[k + 1][0] if k + 1 < len(cards) else self.dur) - 0.2, 0.5, 0.4) * a
            if uu <= 0:
                continue
            c.rect((80, 40, 1840, 330), (10, 11, 13), 0.88 * uu, r=18)
            c.text((120, 74), head, 40, L.INK, uu, "SemiBold")
            yy = 140
            for line in body:
                c.text((120, yy), line, 28, L.INK_SOFT, uu, "Regular")
                yy += 42
        return c.frame()


class Score2(F1.Score):
    """the v1 scoreboard, retitled: every test, not just the race"""
    name = "score2"
    H1, H2 = "CLIMBS OUT? (STRAIGHT, NO DENTING)", "METAL MOVED BY 6.3 N·m (STEEL DENTS)"
    Y0, TITLE_Y = 250, 56
    SUB = "Every test behind the race"


SECTIONS = {"race": Race, "score2": Score2, "corners": Corners, "cutwalls": CutWalls, "rig2": Rig2, "breaking": Breaking,
            "open2": Open2, "lineup2": Lineup2, "winner2": Winner2, "why": F1.Why, "score": F1.Score,
            "verdict2": Verdict2, "cost": Cost, "canada": Canada}


if __name__ == "__main__":
    s = SECTIONS[sys.argv[1]]()
    if len(sys.argv) > 2:
        for x in sys.argv[2:]:
            s.render(still=float(x))
    else:
        s.render()
