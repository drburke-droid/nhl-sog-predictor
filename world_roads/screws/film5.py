"""Cam-out, fifth cut: open hard (a bit popping out, then Canada against the US), and a leaner middle: the
lubricant section, the formula table, the scoreboard and the long charts are gone; the wear and sideways
sections keep only what you can see.

    python film5.py NAME [still times...]
"""
import os, sys, math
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
import film4 as F4

ORDER = F2.ORDER
CA_RED, US_BLUE = (226, 52, 52), (84, 132, 220)


class Section(L.Section):
    pass


# ================================================================== the cold open: a pop, then Canada vs the US
class Cold5(Section):
    """hard and fast: a bit popping out, the square screwdriver's share in Canada against the US, the race, title"""
    name, dur = "cold5", 13.0
    POP_N, POP_F0 = 150, 40          # start the close-up just before the bit climbs out (frame ~68)
    BEATS = [(0.0, 3.2, "pop"), (3.2, 7.4, "canada"), (7.4, 10.6, "race"), (10.6, 13.0, "title")]

    def race_window(self):
        fs = [f for f in (F4.race_fail_frame("race4", d) for d in ORDER) if f is not None]
        return max(0, min(fs) - 20), min(869, max(fs) + 30)

    def frame(self, t):
        t0, t1, kind = [b for b in self.BEATS if b[0] <= t < b[1]][0] if t < self.dur else self.BEATS[-1]
        u = t - t0
        if kind == "pop":
            i = self.POP_F0 + (self.POP_N - 1 - self.POP_F0) * u / (t1 - t0)
            fr, _, _, _ = F2.blended("pop_phillips", i / FPS, self.POP_N, every=1)
            c = Canvas(L.vignette(fr, 0.3))
            F4.hook_text(c, "Why do screws strip?", smooth(u / 0.15) * (1 - smooth((u - 3.0) / 0.15)))
        elif kind == "canada":
            import canada as CM
            im, to = CM.draw((-95, 49, 5600), a_ca=0.55, a_us=0.45)
            fr = cv2.GaussianBlur(np.asarray(im), (0, 0), 6)
            c = Canvas(L.blackout(fr, 0.55))
            ua = smooth(u / 0.25)
            c.text((W / 2, 120), "Square-drive screwdrivers, share of sales", 52, L.INK, ua, "SemiBold", anchor="mm")
            c.text((W / 2, 178), "Home Depot, 2002 (The Globe and Mail)", 26, L.INK_SOFT, ua, "Regular", anchor="mm")
            x0, x1 = 520, 1620
            for k, (lab, pct, col, shown) in enumerate((("CANADA", 55.0, CA_RED, "55%"), ("USA", 5.0, US_BLUE, "under 5%"))):
                y = 330 + k * 190
                g = ease((u - 0.3 - 0.35 * k) / 0.9)
                c.text((x0 - 40, y + 45), lab, 64, L.INK, ua, "Display", anchor="rm")
                c.rect((x0, y, x1, y + 90), (40, 42, 46), 0.8 * ua, r=12)
                c.rect((x0, y, x0 + max(14, (x1 - x0) * pct / 100.0 * g), y + 90), col, ua, r=12)
                c.text((x0 + max(14, (x1 - x0) * pct / 100.0 * g) + 24, y + 45), shown, 58, col, ua * smooth((u - 1.0) / 0.3),
                       "Display", anchor="lm")
            us = smooth((u - 2.0) / 0.2)
            c.text((W / 2, 860), "11× the share", 120, L.TWIST, us, "Display", anchor="mm")
        elif kind == "race":
            f0, f1 = self.race_window()
            i = f0 + (f1 - f0) * u / (t1 - t0)
            fr, _, _, _ = F2.blended("race4", i / FPS, 870)
            c = Canvas(L.vignette(fr, 0.3))
            F4.hook_text(c, "Six screw heads. One drill. Which pops first?", smooth(u / 0.15) * (1 - smooth((u - 3.0) / 0.15)))
        else:
            img = F2.still("why_phillips")
            fr = F2.kenburns(img, u, t1 - t0, 1.2, 1.25)[0] if img is not None else np.zeros((H, W, 3), np.uint8)
            fr = cv2.GaussianBlur(fr, (0, 0), 14)
            c = Canvas(L.blackout(fr, 0.55))
            c.text((W / 2, 470), "CAM-OUT", 210, L.INK, smooth(u / 0.2), "Display", anchor="mm")
            c.text((W / 2, 640), "Which screw head holds best?", 48, L.TWIST, smooth((u - 0.3) / 0.3), "Medium", anchor="mm")
        if kind != "pop" and u < 0.1:                   # a white flash on each cut
            c.flush()
            arr = np.asarray(c.base).astype(np.float32)
            arr[..., :3] = arr[..., :3] + (255 - arr[..., :3]) * (0.45 * (1 - u / 0.1))
            c.base = Image.fromarray(arr.astype(np.uint8), "RGBA")
        return c.frame()

    def cues(self):
        tp = (68 - self.POP_F0) / (self.POP_N - 1 - self.POP_F0) * 3.2
        out = [(0.0, "whir", {"ct": [0, tp + 0.1], "cT": [3.0, 6.0], "Tfull": 8.0, "vel": 0.8}),
               (tp, "pop", {"vel": 1.3}), (tp + 0.04, "clack", {"vel": 0.8})]
        for t0, t1, kind in self.BEATS[1:]:
            out.append((t0 - 0.15, "whoosh", {"dur": 0.35, "vel": 0.7}))
        out += [(3.6, "tick", {"vel": 0.8}), (3.95, "tick", {"vel": 0.8}), (5.2, "ding", {"vel": 0.9})]
        f0, f1 = self.race_window()
        for d in ORDER:
            f = F4.race_fail_frame("race4", d)
            if f is not None and f0 <= f <= f1 and F2.res(f"race4_{d}")["outcome"] == "cam-out":
                out.append((7.4 + (f - f0) / (f1 - f0) * 3.2, "pop", {"vel": 0.9, "pan": (ORDER.index(d) - 2.5) / 3}))
        out.append((10.65, "pop", {"vel": 1.3}))
        return out


# ================================================================== the six, quicker
class Lineup5(F2.Lineup2):
    name, dur = "lineup5", 9.0

    def frame(self, t):
        tt = t * 14.0 / self.dur                         # the 14 s dolly, a little quicker
        fr, i0, i1, w = F2.blended("lineup2", tt, 14 * FPS)
        m0, m1, w = F2.lerp_meta("lineup2", i0, i1, w)
        c = Canvas(L.vignette(fr, 0.25))
        if m0:
            for k, d in enumerate(ORDER):
                h0 = m0["drives"][d]["head"]
                h1 = m1.get("drives", m0["drives"])[d]["head"]
                x = (h0[0] + (h1[0] - h0[0]) * w) * W
                y = min((h0[1] + (h1[1] - h0[1]) * w) * H + 64, 905)
                ak = fade(t, 0.6 + 0.3 * k, self.dur, 0.5, 0.5) * (0.0 if x < 40 or x > W - 40 else 1.0)
                c.label((x, y), V.NAMES[d], ak, 34, L.DRIVE_COL[d], anchor="ma", weight="SemiBold", box=True)
                c.text((x, y + 58), f"{V.SIZES[d]} · {self.YEARS[d]}", 22, L.INK, ak, "Regular", anchor="ma")
        c.caption(["The same wood screw, six ways to turn it, each built to its standard."], fade(t, 0.6, self.dur, 0.5, 0.5),
                  y=1034, size=38)
        return c.frame()


# ================================================================== your old screwdriver: see it, the idea, one result
class Worn5(F4.Worn):
    name, dur = "worn5", 28.0
    T_FACE, T_CHART = 9.0, 18.0
    ENG = False

    def frame(self, t):
        if t < self.T_CHART:
            return super().frame(t)
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        tt = t - self.T_CHART
        u0 = fade(t, self.T_CHART, self.dur, 0.5, 0.5) * a
        c = Canvas()
        c.text((80, 58), "YOUR OLD SCREWDRIVER", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "How much twist before it pops out", 50, L.INK, u0, "SemiBold")
        c.text((80, 160), "the same screws as the race, a straight, firm push", 26, L.INK_SOFT, u0, "Regular")
        rows = [("phillips", "mu06_phillips", "wax_used10_phillips"), ("square", "mu06_square", "wax_used10_square"),
                ("torx", "mu06_torx", "wax_used10_torx")]
        x0, x1 = 560, 1640
        sc = (x1 - x0) / 10.0
        for k, (d, new, worn) in enumerate(rows):
            y = 300 + k * 200
            uk = u0 * smooth((tt - 0.4 - 0.6 * k) / 0.5)
            c.text((80, y + 50), V.NAMES[d], 46, L.DRIVE_COL[d], uk, "SemiBold", anchor="lm")
            for j, (lab, key, col) in enumerate((("new", new, L.HOLD), ("worn out", worn, L.TWIST))):
                T = F4.climb(key)
                yy = y + j * 56
                c.text((x0 - 20, yy + 20), lab, 26, L.INK_SOFT, uk, "Medium", anchor="rm")
                if T is None or T == "missing":
                    c.rect((x0, yy, x1, yy + 40), L.HOLD, 0.85 * uk, r=8)
                    c.text((x1 + 16, yy + 20), "held", 30, L.HOLD, uk, "SemiBold", anchor="lm")
                else:
                    g = ease((tt - 0.8 - 0.6 * k - 0.3 * j) / 0.8)
                    c.rect((x0, yy, x0 + max(10, T * sc * g), yy + 40), L.FAIL, 0.85 * uk, r=8)
                    c.text((x0 + T * sc * g + 16, yy + 20), f"popped out at {T:.1f} N·m", 30, L.FAIL, uk, "SemiBold",
                           anchor="lm")
        c.caption(["A worn-out bit pops out with half the twist, but only where the walls already lean.",
                   "Torx's walls stand straight: worn or not, it held. Bits are cheap: swap them."],
                  fade(tt, 1.5, self.dur - self.T_CHART, 0.5, 0.4) * a, y=1036, size=32)
        return c.frame()


# ================================================================== sideways: the film, then one line
class Side5(F2.SideTest):
    name, dur = "side5", 17.0
    NOTE = ("a light push, like resting 3 kg on it · a waxed screw, as in the race",
            "a gentle twist, as when starting a screw")

    def frame(self, t):
        if t < self.TS:
            return self.film(t)
        c = Canvas()
        a = fade(t, self.TS, self.dur, 0.5, 0.8)
        js = F2.res("side_light_oil_slotted")
        c.text((80, 58), "THE SIDEWAYS TEST", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((W / 2, 360), f"Slotted: a {js['F_slip'] / 9.81:.1f} kg sideways nudge slid it out.", 64, L.FAIL,
               a * smooth((t - self.TS - 0.3) / 0.5), "SemiBold", anchor="mm")
        c.text((W / 2, 500), "Every other drive has walls all round: they held 15 kg.", 54, L.HOLD,
               a * smooth((t - self.TS - 1.6) / 0.5), "SemiBold", anchor="mm")
        c.caption(["Push a slotted screwdriver firmly and its wedge tip grips the slot;",
                   "push lightly and it slides right out."], fade(t, self.TS + 2.6, self.dur, 0.5, 0.6), size=36)
        return c.frame()


# ================================================================== breaking the winner, without the lubricant row
class Breaking5(F2.Breaking):
    name, dur = "breaking5", 30.0

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.6, 0.8)
        c.text((80, 58), "BREAKING THE WINNER", 26, L.INK_SOFT, a, "SemiBold", spacing=3)
        c.text((80, 92), "Everything we threw at Torx", 44, L.INK, a, "SemiBold")
        rows = [("A worn bit", F1.outcome_text("x_worn")),
                ("A soft brass screw", F1.outcome_text("x_brass")),
                ("A soft aluminium screw", F1.outcome_text("x_aluminium")),
                ("Hard steel, twisted to 20 N·m", F1.outcome_text("x_destruct")),
                ("Tilted 8°", F1.outcome_text("x_tilt8")),
                ("Tilted 10°", ("can't sit in the recess: no grip at all", L.FAIL))]
        for k, (lab, (s, col)) in enumerate(rows):
            ak = a * smooth((t - 1.0 - 1.1 * k) / 0.5) * (1 - smooth((t - 10.2) / 0.8))
            y = 200 + k * 72
            c.text((100, y), lab, 34, L.INK, ak, "Medium")
            c.text((900, y), s, 34, col, ak, "SemiBold")
        if t > 10.5:
            for k, name in enumerate(("tilt8", "tilt10")):
                img = F2.still(name)
                if img is None:
                    continue
                tile = cv2.resize(img, (800, 450), interpolation=cv2.INTER_AREA)
                x0, y0 = 120 + k * 880, 250
                uk = a * smooth((t - 11.0 - 1.5 * k) / 0.8)
                c.flush()
                arr = np.asarray(c.base).copy()
                reg = arr[y0:y0 + 450, x0:x0 + 800, :3].astype(np.float32)
                arr[y0:y0 + 450, x0:x0 + 800, :3] = (reg * (1 - uk) + tile * uk).astype(np.uint8)
                c.base = Image.fromarray(arr, "RGBA")
                c.label((x0 + 20, y0 + 20), ["8° off: still biting", "10° off: perched on the rim"][k], uk, 30,
                        L.HOLD if k == 0 else L.FAIL, weight="SemiBold", box=True)
        if t > 20:
            c.caption(["Its upright walls leave no slope to climb, so only tilt beat it:",
                       "past about 8°, the bit can't sit in the recess at all. Keep it straight."],
                      fade(t, 20.0, self.dur, 0.6, 0.8), size=34)
        return c.frame()


# ================================================================== real tests, in one card
class Published5(Section):
    name, dur = "published5", 11.0
    ROWS = [("Drill-press test: Phillips < Robertson < Torx", "the same order as ours", "Tool Test Raw, 2026"),
            ("Torx outlasted Phillips and hex", "as here", "TORX PLUS tests, Stanley Engineered Fastening"),
            ("Slotted slips sideways", "as here", "Assembly magazine, 2011")]

    def frame(self, t):
        c = Canvas()
        a = fade(t, 0.0, self.dur, 0.5, 0.8)
        c.text((W / 2, 150), "Does it match real tests?", 60, L.INK, a, "SemiBold", anchor="mm")
        for k, (claim, agree, src) in enumerate(self.ROWS):
            uk = a * smooth((t - 1.0 - 1.4 * k) / 0.5)
            y = 330 + k * 170
            F1._tick(c, (240, y + 20), True, uk)
            c.text((300, y), claim, 44, L.INK, uk, "SemiBold")
            c.text((300, y + 62), f"{agree} · {src}", 28, L.INK_SOFT, uk, "Regular")
        c.caption(["Wherever it has been measured, the real tests agree."], fade(t, 5.6, self.dur, 0.5, 0.6), size=38)
        return c.frame()

    def cues(self):
        return [(1.0 + 1.4 * k, "tick", {"vel": 0.7}) for k in range(3)]


SECTIONS = {"cold5": Cold5, "lineup5": Lineup5, "worn5": Worn5, "side5": Side5, "breaking5": Breaking5,
            "published5": Published5}

if __name__ == "__main__":
    s = SECTIONS[sys.argv[1]]()
    if len(sys.argv) > 2:
        for x in sys.argv[2:]:
            s.render(still=float(x))
    else:
        s.render()
