"""The eye-exam film, for the version-7 AI: the full phoropter (any lens, the axis knob, the cross-cylinder as
questions only), the chart it can ask about, a patient who only talks now and then, 30 million practice
patients from random buttons, and one nudge from us, disclosed in the film.

Built on film7.py (the standalone film for the version-6 AI): the same opening, textbook and patient scenes,
with the version-7 exams, practice, habits and results.

    python film8.py list | render <name> | frame <name> <t> | all | assemble     -> out/ai_eye_exam_v7.mp4

Data: data/results_q.json (evaluate7.py), data/montage8.json (montage8.py), traces q_day1, q_ai, q_borish
(traces7.py; buttons stored in the version-5 slots the exam scenes draw).
"""
import os, sys, json, math, subprocess
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import film7 as F7
import film6 as F6
import scenes5
import env7 as E7
from film7 import (chip, outcome_of_err, outcome_of, stage_groups, OUT_COL, OUT_TEXT, OUT_SHORT, Hook7, TextbookSteps7,
                   TextbookWorks7, PatientAnswers7, Phoropter7, Compare7, step_no, CH_LINES)
from film6 import Say, CU, E5, ui, clinic, mmss, fmt_n, AI_COL, TB_COL, OUT, XF, Wants5, Learn6, fade_frame, trace
from ui import W, H, BG, INK, INK2, MUTED, GOLD, GREEN, RED, CARD, LINE, PANEL, text, rr, fade, smooth
from scenes import Section, wrap, big_title, para
from record import fixed_pair
from steps7 import STEP_COL, collapse
from scenes5 import Exam5

DATA = os.path.join(HERE, "data")
PREFIX = "q_"
FINAL_N = 30000159
NUDGE_N = 5130379

# ---- the version-7 phoropter in the shared exam scenes: no spin; 1° axis clicks in the 2° slots; the
# cross-cylinder axis question doesn't turn anything; the seven remarks
for slot, lab in ((E5.AXP2, "+1°"), (E5.AXM2, "−1°")):
    CU.BTN[slot] = (slot, lab, "axis", f"Axis {lab}", "turn the cylinder a touch" if lab[0] == "+" else "", "axis")
CU.BTN[E5.JCC_AX] = (E5.JCC_AX, "Axis?", "which way?", "Cylinder AXIS: which way to turn?",
                     "cross-cylinder either side of the axis: “1 or 2?” says which way", "jcc")
CU.BUTTONS[:] = [CU.BTN[b[0]] for b in CU.BUTTONS if b[0] != E5.SPIN]
scenes5.REMARKS = tuple(f"“{r.replace(chr(39), '’')}”" for r in E7.REMARKS)

LEGEND8 = [("1", "Cover an eye (or open both)"),
           ("2", "Lens power: stronger or weaker, read the chart"),
           ("3", "“1 or 2?”  a touch more or less power"),
           ("4", "Is there astigmatism?  (cross-cylinder check)"),
           ("5", "Astigmatism angle: turn the dial"),
           ("6", "Astigmatism strength: more or less"),
           ("7", "Balance the two eyes"),
           ("8", "Prescribe")]
F7.LEGEND = LEGEND8                                    # (film7's legend() and textbook scene read it from there)


def R_():
    return json.load(open(os.path.join(DATA, "results_q.json")))


def stage_of(R, exams, run):
    return next(s for s in R["stages"] if s["exams"] == exams and s["run"] == run)


# ======================================================================== the phoropter, with the chart
class Phoropter8(Section):
    """Phoropter7 with a fifth item, the chart (what the examiner can ask the patient to read)."""
    dur = 32.0
    ITEMS = [("sphere", "Lens power", "Focuses the eye: minus for short sight, plus for long sight."),
             ("cyl", "Astigmatism strength", "For an eye that focuses more in one direction than another."),
             ("axis", "Astigmatism angle", "A dial, from 1° to 180°, turned a degree at a time if need be."),
             ("jcc", "Cross-cylinder", "Flips between two lenses: “Which is clearer, 1 or 2?”"),
             (None, "The chart", "“Read the smallest line you can”, or one line on its own; letters smaller or bigger.")]
    T0, STEP = 3.0, 4.5

    def frame(self, t):
        im, d = ui.new_frame()
        a_all = fade(t, 0, self.dur, 0.5, 0.5)
        k = int((t - self.T0) // self.STEP) if t >= self.T0 else -1
        g = self.ITEMS[k][0] if 0 <= k < len(self.ITEMS) else None
        CU.draw_phoropter(im, 30, 170, 0.6, None, hot=(g, None) if g else None, rings=True,
                          legend_only=[g] if g else ["none"])
        d = ImageDraw.Draw(im, "RGBA")
        big_title(d, W / 2, 40, "The phoropter, and the chart", 54, fade(t, 0.3, 999, 0.5, 0.1) * a_all)
        y = 180
        for i, (grp, head, sub) in enumerate(self.ITEMS):
            al = fade(t, self.T0 + self.STEP * i, 999, 0.5, 0.1) * a_all
            col = CU.GROUP_COL[grp] if grp else CU.CHART
            rr(d, [1010, y, 1022, y + 96], 4, fill=tuple(col) + (int(255 * al),))
            text(d, (1046, y + 4), head, 38, INK, "Bold", a=al)
            para(d, 1046, y + 54, sub, 27, 820, INK2, "Medium", al, lh=1.25)
            y += 136
        al = fade(t, self.T0 + self.STEP * len(self.ITEMS), 999, 0.6, 0.1) * a_all
        big_title(d, W / 2, 950, "The patient looks at the chart through it. Their answers are all the examiner has.",
                  36, al, GOLD, "SemiBold")
        return fade_frame(im, a_all)


# ======================================================================== the patient talks, now and then
class Remarks8(Section):
    """The seven remarks a patient makes, unasked, now and then, after a lens change they notice."""
    dur = 24.0
    ROWS = [("“That's better.”", "better, still well short of their best", (110, 220, 140)),
            ("“That's clear.”", "better, close to the best they can see", (110, 220, 140)),
            ("“That's really clear!”", "better, as good as it gets", (110, 220, 140)),
            ("“That's worse.”", "worse, still close to their best", (255, 170, 90)),
            ("“That's not clear.”", "worse, well short of their best", (255, 130, 90)),
            ("“That's really blurry.”", "much worse", (255, 100, 100)),
            ("“Is there something on this lens?”", "when the letters are very blurry", (255, 100, 100))]

    def frame(self, t):
        im, d = ui.new_frame()
        a = fade(t, 0, self.dur, 0.5, 0.5)
        big_title(d, W / 2, 40, "And now and then, unasked, they say something", 50, fade(t, 0.3, 999, 0.5, 0.1) * a)
        big_title(d, W / 2, 120, "After a lens change they notice (a line of letters or more):", 30,
                  fade(t, 1.0, 999, 0.5, 0.1) * a, INK2, "Medium")
        y = 200
        for i, (q, when, col) in enumerate(self.ROWS):
            ai = fade(t, 2.0 + 1.2 * i, 999, 0.4, 0.1) * a
            text(d, (220, y), q.replace("'", "’"), 40, col, "Bold", "la", ai)
            text(d, (1040, y + 8), when, 30, INK2, "Medium", "la", ai)
            y += 82
        al = fade(t, 12.0, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 800, "Only now and then: some patients chat about 1 change in 20 they notice, "
                                 "others 2 in 5.", 32, al, INK, "SemiBold")
        al = fade(t, 15.5, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 880, "No smile, no running score. The examiner, textbook or AI, hears these too.", 36, al,
                  GOLD, "SemiBold")
        return np.asarray(im)


# ======================================================================== how it learns
class Learn8(Learn6):
    STEPS = [("1", "It examines a patient", "At first every choice is random: it doesn't know what any button does."),
             ("2", "It gets a score", "Points for the glasses, minus the time in the chair. A patient's occasional "
                                      "“That's clear!” or “That's worse.” counts a little too."),
             ("3", "It adjusts", "Choices from an exam that went worse than usual become a little less likely next "
                                 "time. Better than usual: a little more likely.")]
    LAST = "No smile, no mentor, no hints about which buttons matter: just the patients."


# ======================================================================== the learning montage
class Montage8(F7.Montage7):
    """Patient A at checkpoints through practice (data/montage8.json), with 100 test patients at each
    (data/results_q.json, sampled). part 1: before the nudge; part 2: after it."""
    CAPTIONS = {
        (0, "p"): "Patient #1. Random buttons. After 15 minutes the patient gives up and walks out.",
        (5085, "p"): "Still guessing, and for a while it gets worse: nearly everyone walks out.",
        (10004, "p"): "One lesson learned: prescribe before the 15 minutes are up. The glasses are still wrong.",
        (20061, "p"): "A shortcut: open both eyes, prescribe at once. “Still blurry”? More power, try again.",
        (1000428, "p"): "A million patients: still the shortcut for this patient. It barely uses the chart yet: "
                        "about 3 readings an exam.",
        (2500474, "p"): "Now it covers each eye and reads the chart, about 12 times an exam. But every exam "
                        "still opens the same way: both eyes, then prescribe with no lenses at all.",
        (5130379, "p_paused"): "5.1 million patients. Happy, this time. But every exam still opens with that empty "
                               "final check.",
        (5130379, "q_nudged"): "Just after our nudge: one choice is a coin flip now. This patient still got the old "
                               "opening.",
        (6000084, "q"): "Practice did the rest: now it opens by reading the chart, then both eyes, then each eye.",
        (10000280, "q"): "10 million: the same sequence, a little quicker and more accurate.",
        (20000131, "q"): "20 million: its own way of finding astigmatism: the check (4), the dial (5), the "
                         "strength (6), over and over.",
        (FINAL_N, "final"): "After 30 million practice patients: its own sequence.",
    }

    def __init__(self, part, day1, ai, R):
        st = json.load(open(os.path.join(DATA, "montage8.json")))
        lo, hi = (0, 1) if part == 1 else (1, 2)
        self.stages = []
        for s in st:
            after = s["run"] in ("q_nudged", "q", "final")
            if int(after) < lo or int(after) >= hi:
                continue
            key = (s["total"], s["run"])
            if key not in self.CAPTIONS:
                continue
            r = s["rows"][0]
            o, sc = outcome_of_err(r["err"], r["minutes"], r["outcome"] == "walked")
            row = dict(steps=r["steps"], buttons=r["buttons"], outcome=o, score=sc)
            if s["total"] == 0:                                  # the exam shown in full: the AI's first patient
                o, sc = outcome_of(day1)
                row = dict(steps=collapse([x["a"] for x in day1["steps"]]), buttons=len(day1["steps"]), outcome=o,
                           score=sc)
            if s["final"]:                                       # the exam shown in full after practice
                o, sc = outcome_of(ai)
                row = dict(steps=collapse([x["a"] for x in ai["steps"]]), buttons=len(ai["steps"]), outcome=o,
                           score=sc)
                per100 = R["ai"]["outcomes"]
                usual = R["ai"]["summary"]["net"]
            else:
                g = stage_of(R, s["total"], s["run"])
                per100, usual = g["sampled_outcomes"], g["sampled"]["net"]
            per100 = [int(x) for x in np.round(np.array(per100, float) / max(1, sum(per100)) * 100)]
            self.stages.append(dict(total=s["total"], real=after, final=bool(s["final"]), per100=per100,
                                    usual=usual, row=row, caption=self.CAPTIONS[key]))
        self.durs = [14.0 if (part == 1 and i == 0) else 8.5 for i in range(len(self.stages))]
        for i, s in enumerate(self.stages):
            if len(s["caption"]) > 110:
                self.durs[i] = 11.0
        self.starts = np.cumsum([0.0] + self.durs[:-1])
        self.dur = float(sum(self.durs)) + 1.0
        self.sfx = [(float(x) + 0.3, "tick") for x in self.starts]

    def frame(self, t):
        im = Image.fromarray(super().frame(t))
        d = ImageDraw.Draw(im, "RGBA")
        i = int(np.searchsorted(self.starts, t, side="right") - 1)
        s = self.stages[max(0, min(i, len(self.stages) - 1))]
        # (the parent's tag says "patients who smile" / "realistic patients": these patients never smiled)
        rr(d, [1560, 117, 1870, 146], 0, fill=BG + (255,))
        tag = "after practice" if s["final"] else ("after the nudge" if s["real"] else "practising")
        text(d, (1860, 116), tag, 22, GOLD if s["real"] else INK2, "SemiBold", "ra", fade(t, 0, self.dur, 0.5, 0.5))
        return np.asarray(im)


# ======================================================================== the nudge, disclosed
class Nudge8(Section):
    """What we changed, once, at 5.1 million patients, and what practice did with it."""
    dur = 44.0

    def __init__(self, R):
        b = R["before_nudge"]
        self.empty = sum(v for k, v in b["habits"]["openings"] if k == "Next eye > Next eye > Prescribe")
        p0, p1 = stage_of(R, NUDGE_N, "p_paused"), stage_of(R, NUDGE_N, "q_nudged")
        p6 = stage_of(R, 6000084, "q")
        self.nets = [("before the nudge", p0["sampled"]["net"]), ("right after it", p1["sampled"]["net"]),
                     ("870,000 patients later", p6["sampled"]["net"])]
        self.final_net = R["ai"]["summary"]["net"]

    def frame(self, t):
        im, d = ui.new_frame()
        a = fade(t, 0, self.dur, 0.5, 0.5)
        big_title(d, W / 2, 34, "One nudge from us", 56, fade(t, 0.3, 999, 0.5, 0.1) * a, GOLD)
        al = fade(t, 1.2, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 114, "Everything else in this film the AI found by practice. This one thing we changed, "
                                 "once.", 30, al, INK2, "Medium")
        cols = [(330, "BEFORE", 2.5), (960, "THE NUDGE", 13.0), (1590, "AFTER PRACTICE", 24.0)]
        for cx, head, t0 in cols:
            ac = fade(t, t0, 999, 0.6, 0.1) * a
            rr(d, [cx - 290, 180, cx + 290, 700], 22, fill=CARD + (int(255 * ac),), outline=LINE + (int(255 * ac),),
               width=2)
            text(d, (cx, 204), head, 26, GOLD, "Bold", "ma", ac)

        def btn(cx, y, lab, ac, col=INK, sub=None, w=420):
            rr(d, [cx - w / 2, y, cx + w / 2, y + 58], 14, fill=PANEL + (int(255 * ac),),
               outline=tuple(col) + (int(255 * ac),), width=2)
            text(d, (cx, y + 29), lab, 28, col, "SemiBold", "mm", ac)
            if sub:
                text(d, (cx + w / 2 + 12, y + 29), sub, 24, col, "Bold", "lm", ac)

        # before: the habit
        ac = fade(t, 3.5, 999, 0.6, 0.1) * a
        text(d, (330, 260), "Every exam, from about 1 million patients:", 24, INK2, "Medium", "ma", ac)
        for j, lab in enumerate(("1  Next eye", "2  Next eye  (both open)", "3  Prescribe")):
            btn(310, 300 + 74 * j, lab, ac * fade(t, 4.0 + 0.6 * j, 999, 0.4, 0.1), INK if j < 2 else RED,
                "100%" if j == 2 else None, w=380)
        ab = fade(t, 7.0, 999, 0.6, 0.1) * a
        para(d, 70, 540, f"The final check with no lenses at all. Most patients say “still blurry” and get a "
                         f"proper exam; about {100 * self.empty:.0f} in 100 don't, and go home without glasses.",
             25, 540, INK, "Medium", ab, lh=1.3)
        # the nudge
        ac = fade(t, 14.0, 999, 0.6, 0.1) * a
        text(d, (960, 260), "At the third button only:", 24, INK2, "Medium", "ma", ac)
        btn(960, 310, "Prescribe", ac, INK, "50%", w=360)
        btn(960, 390, "Next eye", ac, GREEN, "50%", w=360)
        ab = fade(t, 16.0, 999, 0.6, 0.1) * a
        para(d, 700, 490, "A choice made 100% of the time can't be unlearned by practice: the AI never sees what "
                          "the other buttons would have scored. So we made that one choice a coin flip again. "
                          "Every other choice was kept, and nothing was forced afterwards.", 25, 520, INK, "Medium",
             ab, lh=1.3)
        # after practice
        ac = fade(t, 25.0, 999, 0.6, 0.1) * a
        text(d, (1590, 260), "Two hours of practice later:", 24, INK2, "Medium", "ma", ac)
        for j, lab in enumerate(("1  Read the smallest line", "2  Next eye", "3  Next eye  (both open)")):
            btn(1570, 300 + 74 * j, lab, ac * fade(t, 25.5 + 0.6 * j, 999, 0.4, 0.1), GREEN if j == 0 else INK,
                "100%" if j == 0 else None, w=380)
        ab = fade(t, 28.5, 999, 0.6, 0.1) * a
        para(d, 1330, 540, "Within an hour it chose “Next eye” every time. Then, by itself, it moved the chart to "
                           "the very first button: measure the vision before anything else.", 25, 540, INK, "Medium",
             ab, lh=1.3)
        # points per patient
        ab = fade(t, 33.0, 999, 0.6, 0.1) * a
        text(d, (W / 2, 740), "POINTS PER PATIENT, AFTER CHAIR TIME  (2,000 test patients, the AI still practising)",
             22, MUTED, "Bold", "ma", ab)
        for j, (lab, v) in enumerate(self.nets):
            aj = fade(t, 33.5 + 1.0 * j, 999, 0.5, 0.1) * a
            cx = 480 + 480 * j
            text(d, (cx, 780), f"{v:+.0f}", 80, AI_COL, "Bold", "ma", aj)
            text(d, (cx, 880), lab, 28, INK, "SemiBold", "ma", aj)
        ab = fade(t, 38.0, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 960, f"After 30 million: {self.final_net:+.0f}. We changed one choice, once; "
                                 "the rest was practice.", 32, ab, GOLD, "SemiBold")
        return np.asarray(im)


# ======================================================================== what it learned to ask
class Habits8(Section):
    """Chart readings per exam through practice, then what the finished AI and the textbook script ask."""
    dur = 40.0

    def __init__(self, R):
        st = [s for s in R["stages"] if s["run"] in ("p", "q") and s["exams"] >= 10000]   # (before 10,000: random pressing)
        self.xs = np.array([s["exams"] for s in st], float)
        self.ys = np.array([s["habits"]["mean_count"]["chart reads"] for s in st])
        ai, tb = R["ai"]["habits"], R["textbook"]["habits"]
        mc = lambda h, *ks: sum(h["mean_count"][k] for k in ks)
        self.rows = [("Chart readings", mc(ai, "chart reads"), mc(tb, "chart reads")),
                     ("“1 or 2?”: more or less power", mc(ai, "1 or 2? (sphere)"), mc(tb, "1 or 2? (sphere)")),
                     ("Is there astigmatism? (the check)", mc(ai, "cross-cyl check"), mc(tb, "cross-cyl check")),
                     ("Cross-cylinder “1 or 2?”: angle, strength", mc(ai, "cross-cyl axis", "cross-cyl power"),
                      mc(tb, "cross-cyl axis", "cross-cyl power")),
                     ("Balance the two eyes", mc(ai, "balance"), mc(tb, "balance"))]
        self.mins = (R["ai"]["summary"]["minutes"], R["textbook"]["summary"]["minutes"],
                     tb["minutes_by_kind"]["chart"])
        self.nudge_x = NUDGE_N

    def frame(self, t):
        im, d = ui.new_frame()
        a = fade(t, 0, self.dur, 0.5, 0.5)
        big_title(d, W / 2, 34, "Did it learn to ask what the patient can see?", 52, fade(t, 0.3, 999, 0.5, 0.1) * a)
        # the curve: chart readings per exam
        X0, X1, Y0, Y1 = 170, 1040, 860, 240
        lx0, lx1 = 4.0, math.log10(4e7)
        ymax = 16.0
        px = lambda x: X0 + (math.log10(x) - lx0) / (lx1 - lx0) * (X1 - X0)
        py = lambda y: Y0 - y / ymax * (Y0 - Y1)
        al = fade(t, 1.0, 999, 0.5, 0.1) * a
        text(d, (X0, 170), "“READ THE SMALLEST LINE” OR “READ THIS LINE”, PER EXAM", 21, MUTED, "Bold", a=al)
        for v in (0, 5, 10, 15):
            d.line([(X0, py(v)), (X1, py(v))], fill=LINE + (int(255 * al),), width=1)
            text(d, (X0 - 14, py(v)), f"{v}", 22, MUTED, "SemiBold", "rm", al)
        for x, lab in ((1e4, "10,000"), (1e5, "100,000"), (1e6, "1 million"), (1e7, "10 million")):
            text(d, (px(x), Y0 + 14), lab, 20, MUTED, "SemiBold", "ma", al)
        text(d, ((X0 + X1) / 2, Y0 + 48), "practice patients", 22, INK2, "Medium", "ma", al)
        g = smooth((t - 2.0) / 7.0)
        n = max(1, int(len(self.xs) * g))
        pts = [(px(x), py(y)) for x, y in zip(self.xs[:n], self.ys[:n])]
        if len(pts) > 1:
            d.line(pts, fill=tuple(AI_COL) + (int(255 * al),), width=5, joint="curve")
        for p in pts:
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=tuple(AI_COL) + (int(255 * al),))
        an = fade(t, 7.0, 999, 0.5, 0.1) * a
        xn = px(self.nudge_x)
        d.line([(xn, Y1 - 10), (xn, Y0)], fill=GOLD + (int(200 * an),), width=2)
        text(d, (xn - 8, Y1 - 14), "the nudge", 20, GOLD, "SemiBold", "rd", an)
        ac = fade(t, 9.0, 999, 0.6, 0.1) * a
        para(d, X0, 950, "Nobody told it the chart matters. At 20,000 patients it almost never asked; by 2.5 million, "
                         "about 12 times an exam.", 26, 900, GOLD, "SemiBold", ac, lh=1.3)
        # the table: the finished AI and the textbook script
        TX = 1130
        ah = fade(t, 13.0, 999, 0.6, 0.1) * a
        text(d, (TX, 170), "PER EXAM, THE SAME 5,000 PATIENTS", 21, MUTED, "Bold", a=ah)
        text(d, (TX + 560, 210), "AI", 28, AI_COL, "Bold", "ma", ah)
        text(d, (TX + 690, 210), "TEXTBOOK", 24, TB_COL, "Bold", "ma", ah)
        text(d, (TX + 690, 240), "as a script", 18, TB_COL, "Medium", "ma", ah)
        for j, (lab, va, vt) in enumerate(self.rows):
            aj = fade(t, 14.0 + 1.6 * j, 999, 0.5, 0.1) * a
            y = 290 + 84 * j
            para(d, TX, y, lab, 26, 480, INK, "SemiBold", aj, lh=1.2)
            text(d, (TX + 560, y + 2), f"{va:.0f}" if va >= 0.5 else ("0" if va < 0.05 else "<1"), 40, AI_COL, "Bold",
                 "ma", aj)
            text(d, (TX + 690, y + 2), f"{vt:.0f}" if vt >= 0.5 else ("0" if vt < 0.05 else "<1"), 40, TB_COL, "Bold",
                 "ma", aj)
        y = 290 + 84 * len(self.rows)
        aj = fade(t, 14.0 + 1.6 * len(self.rows), 999, 0.5, 0.1) * a
        text(d, (TX, y), "Minutes in the chair", 26, INK, "SemiBold", a=aj)
        text(d, (TX + 560, y + 2), mmss(self.mins[0]), 40, AI_COL, "Bold", "ma", aj)
        text(d, (TX + 690, y + 2), mmss(self.mins[1]), 40, TB_COL, "Bold", "ma", aj)
        ac = fade(t, 25.0, 999, 0.6, 0.1) * a
        para(d, TX, 790, f"The script reads the chart after every quarter-dioptre step: {mmss(self.mins[2])} of its "
                         f"{mmss(self.mins[1])}. The AI reads it about {self.rows[0][1]:.0f} times an exam.", 26, 740,
             INK, "Medium", ac, lh=1.3)
        ac = fade(t, 31.0, 999, 0.6, 0.1) * a
        para(d, TX, 900, "And it never asks the cross-cylinder's “1 or 2?” about the angle or strength: its "
                         "astigmatism tool is the check, asked again and again.", 26, 740, GOLD, "SemiBold", ac, lh=1.3)
        return np.asarray(im)


# ======================================================================== the two sequences side by side
class Compare8(Compare7):
    POINTS = [
        ("The AI reads the chart first, then opens both eyes and adds power a quarter at a time.", "first_both"),
        ("Astigmatism: the textbook asks the cross-cylinder “1 or 2?” for angle and strength. The AI asks only the "
         "check (4), again and again, turning the dial (5) and adding strength (6).", "astig"),
        ("No balancing (7): the AI finishes one eye at a time, then prescribes.", "end"),
    ]

    def __init__(self, tb, ai, dur=40.0):
        super().__init__(tb, ai, dur)
        self.sfx = [(8.0 + 9.0 * i, "tick") for i in range(len(self.POINTS))]

    def hi(self, which, row, gi, lab, n_groups):
        if which == "first_both":
            return row == "ai" and gi <= 1
        if which == "astig":
            return lab in ("4", "5", "6")
        if which == "end":
            return (row == "tb" and lab == "7") or (row == "ai" and gi >= n_groups - 2)
        return False

    def frame(self, t):
        # (film7's layout, with the captions 9 seconds apart)
        return super().frame(8.0 + (t - 8.0) * 8.0 / 9.0 if t > 8.0 else t)


# ======================================================================== results
class Results8(Section):
    """The AI and the textbook script on the same 5,000 simulated patients."""
    dur = 30.0

    def __init__(self, R):
        ai, tb = R["ai"], R["textbook"]
        pct = lambda v: f"{100 * v:.0f}%" if v < 0.995 else (">99%" if v < 1 else "100%")
        self.rows = [("Overall lens power within ¼ D", pct(ai["summary"]["se_within_025"]),
                      pct(tb["summary"]["se_within_025"])),
                     ("Overall lens power within ½ D", pct(ai["summary"]["se_within_050"]),
                      pct(tb["summary"]["se_within_050"])),
                     ("Astigmatism angle within 10°  (0.75 D or more)", pct(ai["axis"]["within_10"]),
                      pct(tb["axis"]["within_10"])),
                     ("Happy patients", f"{100 * ai['summary']['happy']:.0f} of 100",
                      f"{100 * tb['summary']['happy']:.0f} of 100"),
                     ("Walked out at 15 minutes", f"{100 * ai['walkouts']:.0f} of 100", f"{100 * tb['walkouts']:.0f} of 100"),
                     ("Time in the chair", mmss(ai["summary"]["minutes"]), mmss(tb["summary"]["minutes"]))]
        self.n = R["meta"]["test_patients"]

    def frame(self, t):
        im, d = ui.new_frame()
        a = fade(t, 0, self.dur, 0.5, 0.5)
        big_title(d, W / 2, 40, "How close did they get?", 54, fade(t, 0.3, 999, 0.5, 0.1) * a)
        big_title(d, W / 2, 124, f"The same {fmt_n(self.n)} new simulated patients, typical reliability. In a simulation "
                                 "the true prescription is known.", 28, fade(t, 1.0, 999, 0.5, 0.1) * a, INK2, "Medium")
        X0, XA, XT = 260, 1230, 1560
        ah = fade(t, 2.0, 999, 0.5, 0.1) * a
        text(d, (XA, 200), "THE AI", 30, AI_COL, "Bold", "ma", ah)
        text(d, (XT, 200), "THE TEXTBOOK", 30, TB_COL, "Bold", "ma", ah)
        text(d, (XT, 238), "written as a script", 22, TB_COL, "Medium", "ma", ah)
        for i, (lab, va, vt) in enumerate(self.rows):
            ai_ = fade(t, 3.0 + 1.7 * i, 999, 0.5, 0.1) * a
            y = 290 + 92 * i
            rr(d, [X0 - 30, y - 12, 1720, y + 70], 16, fill=CARD + (int(200 * ai_),))
            text(d, (X0, y + 29), lab, 32, INK, "SemiBold", "lm", ai_)
            text(d, (XA, y + 29), va, 44, AI_COL, "Bold", "mm", ai_)
            text(d, (XT, y + 29), vt, 44, TB_COL, "Bold", "mm", ai_)
        al = fade(t, 15.0, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 870, "The script follows the textbook steps literally: real optometrists are quicker. Its "
                                 "accuracy is close to the published 81%.", 28, al, INK2, "Medium")
        al = fade(t, 19.0, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 940, "Simulated patients, not real ones: the real test of any refraction is a real patient.",
                  32, al, GOLD, "SemiBold")
        return np.asarray(im)


class Reliability8(Section):
    """Consistency: the same patients examined twice, AI and textbook script, three reliability settings."""
    dur = 24.0

    def __init__(self, R):
        self.vals = [(dk, R["ai"]["by_dial"][dk]["agree"]["se_025"], R["textbook"]["by_dial"][dk]["agree"]["se_025"])
                     for dk in ("0.5", "1.0", "2.0")]

    def frame(self, t):
        im, d = ui.new_frame()
        a = fade(t, 0, self.dur, 0.5, 0.5)
        big_title(d, W / 2, 40, "And when patients are less sure?", 54, fade(t, 0.3, 999, 0.5, 0.1) * a)
        big_title(d, W / 2, 124, "Each simulated patient examined twice, fresh answers each time. "
                                 "Do the two prescriptions agree within ¼ D?", 28, fade(t, 1.0, 999, 0.5, 0.1) * a, INK2,
                  "Medium")
        base, top = 830, 420
        al = fade(t, 1.5, 999, 0.5, 0.1) * a
        for k, (who, col) in enumerate((("THE AI", AI_COL), ("THE TEXTBOOK (script)", TB_COL))):
            d.rounded_rectangle([1530, 560 + 50 * k, 1560, 590 + 50 * k], 6, fill=tuple(col) + (int(255 * al),))
            text(d, (1576, 575 + 50 * k), who, 28, INK, "SemiBold", "lm", al)
        for j, (dk, v_ai, v_tb) in enumerate(self.vals):
            cx = 420 + 480 * j
            aj = fade(t, 2.5 + 2.5 * j, 999, 0.5, 0.1) * a
            F6.Consistency.dial_icon(d, cx, 240, 50, {"0.5": 0.15, "1.0": 0.5, "2.0": 0.85}[dk], aj)
            text(d, (cx, 270), {"0.5": "STEADY", "1.0": "TYPICAL", "2.0": "UNSURE"}[dk] + " PATIENTS", 26, INK, "Bold",
                 "ma", aj)
            g = smooth((t - 2.9 - 2.5 * j) / 1.2)
            for k, (v, col) in enumerate(((v_ai, AI_COL), (v_tb, TB_COL))):
                x = cx - 115 + 120 * k
                hgt = (base - top) * v * g
                d.rectangle([x, base - hgt, x + 110, base], fill=tuple(col) + (int(255 * aj),))
                text(d, (x + 55, base - hgt - 12), f"{100 * v:.0f}%", 40, INK, "Bold", "md", aj * min(1, g * 2))
        al = fade(t, 11.0, 999, 0.6, 0.1) * a
        big_title(d, W / 2, 900, "Shakier answers cost some consistency, for any examiner.", 36, al, GOLD, "SemiBold")
        return np.asarray(im)


# ======================================================================== captions for the two exams
def make_notes8(ai, tb):
    def first(tr, cond, lo=0):
        st = tr["steps"]
        return next((k for k in range(lo, len(st)) if cond(st[k])), None)

    def nth(tr, cond, n):
        ks = [k for k, s in enumerate(tr["steps"]) if cond(s)]
        return ks[n] if len(ks) > n else None

    N = {}
    # ---- the textbook (Borish) exam
    t_trial = first(tb, lambda s: s["a"] == E5.SM100)
    t_smudge = first(tb, lambda s: s.get("remark", -1) == 6)
    t_fog = first(tb, lambda s: s["a"] == E5.SP25)
    t_chk = first(tb, lambda s: s["a"] in (E5.CHK_180, E5.CHK_45) and s["code"] in (0, 1))
    t_turn = first(tb, lambda s: s["a"] in (E5.AXP15, E5.AXM15, E5.AXP5, E5.AXM5, E5.AXP2, E5.AXM2), t_chk or 0)
    t_pw = first(tb, lambda s: s["a"] == E5.JCC_PW)
    t_ax = first(tb, lambda s: s["a"] == E5.JCC_AX)
    t_push = first(tb, lambda s: s["a"] == E5.CMP_P)
    t_l = nth(tb, lambda s: s["a"] == E5.NEXT, 0)
    t_b = nth(tb, lambda s: s["a"] == E5.NEXT, 1)
    t_bal = first(tb, lambda s: s["a"] == E5.BALANCE)
    t_clear = first(tb, lambda s: s["a"] == E5.OU_M, t_bal or 0)
    N["tb_exam"] = {k: v for k, v in {
        0: "Right eye first, left eye covered. “Read the smallest line you can.”",
        t_trial: "No starting point: try −2.00, then +2.00. Then a whole dioptre at a time, reading the chart.",
        t_smudge: "+2.00 on a short-sighted eye: very blurry. The patient asks if something is on the lens.",
        t_fog: "Best sphere: plus until the letters blur, then minus a quarter at a time, reading the chart each time.",
        t_chk: "Is there astigmatism? The cross-cylinder at 180° or 90°: “1 or 2?”",
        t_turn: "A preference: the examiner turns the dial there and adds a little astigmatism lens.",
        t_pw: "Cylinder POWER: “1 or 2?” More or less? (Small cylinder: power first.)",
        t_ax: "Cylinder AXIS: “1 or 2?” Turn toward the clearer side, until the answers reverse.",
        t_push: "“+0.25: 1 or 2?” If the extra plus is no worse, keep it: no more minus than the eye needs.",
        t_l: "The left eye, right eye covered: all of it again.",
        t_b: "Both eyes open: fog both, split the chart with prism, make the two eyes equal…",
        t_clear: "…then clear the fog together, and the final check."}.items() if k is not None}
    N["tb_slow"] = tuple(range(0, 4))
    # ---- the AI's exam
    na = {0: "Patient A again. Its first button: “Read the smallest line you can”, right eye, no lenses."}
    k_ou = first(ai, lambda s: s["a"] == E5.OU_M)
    if k_ou is not None:
        na[k_ou] = "Then both eyes open, and more minus on both, a quarter at a time."
    k_lr = first(ai, lambda s: s["a"] == E5.R_P and s["phase"] == 2)
    if k_lr is not None:
        na[k_lr] = "There's no “−0.25 left eye” button: minus on both, plus on the right, moves the left eye alone."
    k_over = first(ai, lambda s: s["phase"] == 2 and min(s["after"][0][0], s["after"][1][0]) <=
                   min(ai["patient"]["S"], ai["patient"]["S_os"]) - 2.0)
    if k_over is not None:
        na[k_over] = "Far more minus than this eye needs. A young eye can focus through it; it sorts it out later."
    for eye, name in ((0, "Right eye"), (1, "Left eye")):
        k_e = first(ai, lambda s: s["phase"] == eye and s["a"] in (E5.CHK_180, E5.CHK_45))
        if k_e is not None:
            na[k_e] = f"{name}, the other covered: is there astigmatism? The check at 180° or 90°."
        k_t = first(ai, lambda s: s["phase"] == eye and s["a"] in (E5.AXP15, E5.AXM15), (k_e or 0) if eye == 0 else 0)
        if k_t is not None and k_t not in na:
            na[k_t] = f"{name}: it turns the angle dial, 15° at a time, then adds astigmatism lens."
        k_s = first(ai, lambda s: s["phase"] == eye and s["a"] in (E5.CHK_180, E5.CHK_45) and s["code"] == 2)
        if k_s is not None and k_s not in na:
            na[k_s] = "The same check again after each change, until the patient says “they look the same”."
    k_rx = len(ai["steps"]) - 1
    k_back = max((k for k, s in enumerate(ai["steps"]) if s["a"] == E5.NEXT), default=None)
    if k_back is not None and k_back not in na:
        na[k_back] = "Back to the right eye for a last adjustment, then prescribe."
    N["ai_exam"], N["ai_slow"] = na, tuple(range(0, 4))
    return N


def exam(tr, *args, **kw):
    ex = Exam5(tr, *args, **kw)
    ex.halo, ex.step_no = True, step_no
    return ex


# ======================================================================== the film
def sections():
    R = R_()
    d1, ai, tb = trace("q_day1"), trace("q_ai"), trace("q_borish")
    N = make_notes8(ai, tb)
    S = {}
    S["hook"] = Hook7()
    S["hired"] = Say([(0.5, "An optometrist hires an AI", 64, INK, "Bold"),
                      (2.0, "Its job: the refraction, the part of the eye exam that measures your glasses prescription.",
                       38, INK2, "Medium"),
                      (5.5, "That leaves the optometrist more time for the rest of the exam: the health of your eyes, "
                            "from the front to the retina, how your two eyes work together, contact lenses, and more.",
                       34, INK2, "Medium"),
                      (11.0, "Every patient in this video is simulated. The AI has never examined a real person.", 32,
                       GOLD, "SemiBold")], 16.0)
    S["phoropter"] = Phoropter8()
    S["textbook"] = TextbookSteps7()
    S["works"] = TextbookWorks7()
    S["patients"] = PatientAnswers7()
    S["remarks"] = Remarks8()
    S["ai_start"] = Say([(0.5, "The AI starts with nothing", 64, INK, "Bold"),
                         (2.0, "It doesn't know what a lens does, what the questions mean, or that the chart matters.",
                          38, INK2, "Medium"),
                         (4.6, "It has every control on the phoropter: any lens power, the angle dial a degree at a "
                               "time, the cross-cylinder, prism, and the chart.", 36, INK2, "Medium"),
                         (8.2, "After each patient, it gets a score.", 44, GOLD, "SemiBold")], 12.0)
    S["wants"] = Wants5()
    S["learn"] = Learn8()
    k1 = next((k for k, x in enumerate(d1["steps"]) if x["code"] in (7, 8, 9)), None)
    n1 = {0: "Its very first practice patient. It has no idea what any button does: every choice is random."}
    if k1 is not None:
        n1[k1] = "It tries prescribing. The patient: “It’s still blurry.” The exam goes on."
    S["day1_exam"] = exam(d1, "PATIENT #1", "before any practice", slow=range(6), notes=n1, outro=6.0, fast_beat=0.05)
    S["montage1"] = Montage8(1, d1, ai, R)
    S["nudge"] = Nudge8(R)
    S["montage2"] = Montage8(2, d1, ai, R)
    S["habits"] = Habits8(R)
    S["ai_title"] = Say([(0.4, "After 30 million practice patients", 60, INK, "Bold"),
                         (1.6, "Patient A again, at full speed.", 36, INK2, "Medium")], 6.0)
    S["ai_exam"] = exam(ai, "THE AI", f"after {fmt_n(FINAL_N)} practice patients", notes=N["ai_exam"],
                        slow=N["ai_slow"])
    S["tb_title"] = Say([(0.4, "The textbook, same patient", 60, INK, "Bold"),
                         (1.6, "Written as a script: the same buttons, the same patient, the same kind of answers.", 36,
                          INK2, "Medium")], 6.0)
    S["tb_exam"] = exam(tb, "THE TEXTBOOK", "the same patient, step by step", who="TEXTBOOK", who_col=TB_COL,
                        notes=N["tb_exam"], slow=N["tb_slow"], fast_beat=0.12)
    S["compare"] = Compare8(tb, ai)
    S["results"] = Results8(R)
    S["reliability"] = Reliability8(R)
    S["outro"] = Say([(0.5, "Dr. Borish built his sequence from years of teaching and practice.", 42, INK, "SemiBold"),
                      (3.0, "The AI needed 30 million simulated patients, and one nudge from us, to find one of its own.",
                       42, INK, "SemiBold"),
                      (6.0, "Nobody told it to read the chart. It learned to start there.", 40, GOLD, "SemiBold"),
                      (10.0, "Every patient here is simulated. The AI has never examined a real person: this is a "
                             "demonstration, not a clinical tool. If your vision changes, see your optometrist.", 28,
                       INK2, "Medium")], 18.0)
    return S


ORDER = ["hook", "hired", "phoropter", "textbook", "works", "patients", "remarks", "ai_start", "wants", "learn",
         "day1_exam", "montage1", "nudge", "montage2", "habits", "ai_title", "ai_exam", "tb_title", "tb_exam", "compare",
         "results", "reliability", "outro"]


def order():
    S = sections()
    return [n for n in ORDER if n in S], S


def render(name):
    _, S = order()
    S[name].render(PREFIX + name)


def render_all(names=None, par=4):
    names = names or order()[0]

    def one(nm):
        log = open(os.path.join(OUT, f"{PREFIX}{nm}.log"), "w")
        r = subprocess.run([sys.executable, "film8.py", "render", nm], cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        print(f"  {nm}: exit {r.returncode}", flush=True)
        return r.returncode

    _, S = order()
    names = sorted(names, key=lambda n: -S[n].dur)
    with ThreadPoolExecutor(par) as ex:
        codes = list(ex.map(one, names))
    assert not any(codes), "a section failed"


def assemble():
    import film
    names, S = order()
    paths = [os.path.join(OUT, f"{PREFIX}{s}.mp4") for s in names]
    ds = [film.dur(p) for p in paths]
    off = [0.0]
    for dd in ds[:-1]:
        off.append(off[-1] + dd - XF)
    total = off[-1] + ds[-1]
    O = dict(zip(names, off))
    for s, o, dd in zip(names, off, ds):
        print(f"  {s:12s} {o:7.2f} + {dd:6.2f}")
    print(f"total {total:.2f} s ({int(total // 60)}:{total % 60:04.1f})", flush=True)
    vid = os.path.join(OUT, "_video8.mp4")
    args = ["ffmpeg", "-y", "-v", "error"]
    for p in paths:
        args += ["-i", p]
    fc, last = [], "0:v"
    for k in range(1, len(names)):
        fc.append(f"[{last}][{k}:v]xfade=transition=fade:duration={XF}:offset={off[k]:.3f}[v{k}]")
        last = f"v{k}"
    args += ["-filter_complex", ";".join(fc), "-map", f"[{last}]", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
             "-pix_fmt", "yuv420p", "-r", "30", vid]
    subprocess.run(args, check=True)
    sys.path.insert(0, os.path.join(ROOT, "flights"))
    import score as SC
    events = []
    for s in names:
        events += [(O[s] + tt, k) for tt, k in getattr(S[s], "sfx", [])]
    g = lambda k, dflt=0.0: O.get(k, dflt)
    energy = [(0, 0.3), (g("phoropter"), 0.35), (g("textbook"), 0.35), (g("works"), 0.4), (g("patients"), 0.35),
              (g("ai_start"), 0.45), (g("learn"), 0.4), (g("day1_exam"), 0.35), (g("montage1"), 0.6),
              (g("nudge"), 0.45), (g("montage2"), 0.6), (g("habits"), 0.5), (g("ai_title"), 0.5), (g("ai_exam"), 0.4),
              (g("tb_exam"), 0.35), (g("compare"), 0.55), (g("results"), 0.7), (g("reliability"), 0.55),
              (g("outro"), 0.4), (total, 0.0)]
    sc = SC.Score(total, sorted(energy), [(g("montage1"), 0.6), (g("results"), 0.7)],
                  [(g("ai_title") - 2.0, g("ai_title")), (g("results") - 2.0, g("results"))],
                  transpose_at=g("ai_title"), final_at=g("outro") + 0.5, intro_hit=False)
    sc.compose()
    mix = sc.mix() * 0.7
    mix = mix + film.sfx(mix.shape[1], SC.SR, events)
    wav = os.path.join(OUT, "score8.wav")
    SC.write(mix, wav)
    final = os.path.join(OUT, "ai_eye_exam_v7.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", vid, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", final], check=True)
    os.remove(vid)
    json.dump({"sections": {s: [O[s], dd] for s, dd in zip(names, ds)}, "total": total},
              open(os.path.join(OUT, "timeline8.json"), "w"), indent=1)
    print("wrote", final)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        names, S = order()
        tot = 0
        for n in names:
            print(f"{n:12s} {S[n].dur:6.1f}s")
            tot += S[n].dur - XF
        print(f"total ~{tot + XF:.0f}s")
    elif cmd == "render":
        render(sys.argv[2])
    elif cmd == "frame":
        _, S = order()
        Image.fromarray(S[sys.argv[2]].frame(float(sys.argv[3]))).save(os.path.join(OUT, f"frame8_{sys.argv[2]}.png"))
    elif cmd == "all":
        render_all()
        assemble()
    elif cmd == "assemble":
        assemble()
