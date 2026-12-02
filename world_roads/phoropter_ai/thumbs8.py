"""Thumbnails for the version-7 eye-exam film (film8.py), 1280x720.

    python thumbs8.py      -> out/thumb8_A.png (the textbook's steps vs the AI's), thumb8_B.png (patient #1 vs
                              after 30 million practice patients, 100 patients each), thumb8_C.png (chart readings
                              per exam through practice: "nobody told it to read the chart")
"""
import os, json, math
from PIL import Image, ImageDraw
import ui
from thumbs import shadow_text
from thumbs3 import canvas, W, H
from thumbs7 import chip, grid, TB_COL, AI_COL, OUT_COL
from film7 import stage_groups

HERE = ui.HERE


def thumb_A():
    """The textbook's step order and the AI's (patient A, right eye), as numbered chips."""
    ai = json.load(open(os.path.join(HERE, "data", "traces", "q_ai.json")))
    g = stage_groups(ai)
    seq = (g[0][1] + g[1][1] + g[2][1])[:9]                # read, both eyes, then the right eye
    im, d = canvas()
    shadow_text(d, (640, 18), "AN AI LEARNED THE EYE EXAM", 66, ui.INK)
    rows = [("TEXTBOOK", TB_COL, ["1", "2", "4", "5", "6", "2", "3", "7", "8"]), ("AI", AI_COL, seq)]
    for j, (lab, col, s) in enumerate(rows):
        y = 195 + j * 230
        shadow_text(d, (180, y + 26), lab, 56, col)
        for k, x in enumerate(s):
            chip(d, 360 + k * 96, y, x, 84)
    shadow_text(d, (640, 650), "30 million practice patients, its own order", 40, ui.GOLD)
    im.save(os.path.join(ui.OUT, "thumb8_A.png"))


def thumb_B():
    """100 test patients before any practice and after 30 million practice patients."""
    R = json.load(open(os.path.join(HERE, "data", "results_q.json")))
    first = R["stages"][0]["sampled_outcomes"]
    last = R["ai"]["outcomes"]
    norm = lambda o: [int(round(100 * x / sum(o))) for x in o]
    first, last = norm(first), norm(last)
    im, d = canvas()
    shadow_text(d, (640, 14), "30 MILLION PATIENTS LATER", 66, ui.INK)
    grid(d, 95, 200, first)
    grid(d, 795, 200, last)
    shadow_text(d, (290, 112), "NO PRACTICE", 52, OUT_COL["review"])
    shadow_text(d, (990, 112), "AFTER PRACTICE", 52, OUT_COL["happy"])
    shadow_text(d, (290, 612), f"{first[0]} happy, {first[4]} walk out", 34, ui.INK2)
    shadow_text(d, (990, 612), f"{last[0]} happy of 100", 34, ui.INK2)
    d.polygon([(545, 375), (655, 375), (655, 345), (725, 395), (655, 445), (655, 415), (545, 415)], fill=ui.GOLD)
    im.save(os.path.join(ui.OUT, "thumb8_B.png"))


def thumb_C():
    """Chart readings per exam through practice, from almost none to about a dozen."""
    R = json.load(open(os.path.join(HERE, "data", "results_q.json")))
    st = [s for s in R["stages"] if s["run"] in ("p", "q") and s["exams"] >= 10000]
    im, d = canvas()
    shadow_text(d, (640, 16), "NOBODY TOLD IT TO READ THE CHART", 60, ui.INK)
    X0, X1, Y0, Y1 = 150, 1180, 600, 170
    lx0, lx1 = 4.0, math.log10(4e7)
    px = lambda x: X0 + (math.log10(x) - lx0) / (lx1 - lx0) * (X1 - X0)
    py = lambda y: Y0 - y / 16 * (Y0 - Y1)
    d.line([(X0, Y0), (X1, Y0)], fill=ui.INK2, width=3)
    pts = [(px(s["exams"]), py(s["habits"]["mean_count"]["chart reads"])) for s in st]
    d.line(pts, fill=AI_COL, width=12, joint="curve")
    for x, lab in ((1e4, "10K"), (1e5, "100K"), (1e6, "1M"), (1e7, "10M")):
        d.text((px(x), Y0 + 12), lab, font=ui.ST.font(30, "Bold"), fill=ui.INK2, anchor="ma")
    shadow_text(d, (420, 210), "“READ THE SMALLEST LINE”", 36, ui.GOLD)
    shadow_text(d, (420, 256), "per exam, as it practised", 30, ui.INK2)
    shadow_text(d, (640, 660), "an AI works out its own eye exam", 38, ui.GOLD)
    im.save(os.path.join(ui.OUT, "thumb8_C.png"))


if __name__ == "__main__":
    os.makedirs(ui.OUT, exist_ok=True)
    thumb_A()
    thumb_B()
    thumb_C()
    print("thumbnails written")
