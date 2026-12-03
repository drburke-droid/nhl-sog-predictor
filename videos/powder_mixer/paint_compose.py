"""
Part 2 film: the whisk (the Mix-Off's champion) against a paint shaker, tinting
a gallon of paint.  Lays the rendered cutaway frames (paint_scene.py
--sequence film) under the scores, chart and cards, in the Mix-Off's style.

    python paint_compose.py --out mix_off_part2_silent.mp4 [--scale 1.5]
    python make_film.py finish --out mix_off_part2_silent.mp4 --final the_mix_off_part2.mp4

Writes <out>_timeline.json for film_score.py.
"""
import argparse
import json
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw

import film_compose as F
from paint_scene import REALTIME, fast_forward, film_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
SHAKER = (235, 104, 52)                 # #eb6834, the machine's accent
WHISK = F.tool_rgb("whisk")
EVEN = 0.10                              # "evenly coloured": colour strength varies by under 10% (std / mean)
READ_WPS, READ_LEAD = 3.0, 1.5           # text stays up for 1.5 s plus 3 words a second


def read_time(*texts, minimum=4.0):
    words = sum(len(str(x).split()) for x in texts)
    return max(minimum, READ_LEAD + words / READ_WPS)


def card_time(lines, extra=()):
    return read_time(*[l[0] for l in lines], *extra)


class Side:
    def __init__(self, d, label, unit, col):
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        z = np.load(os.path.join(d, "meta.npz"))
        self.t, self.mix, self.fine = z["t"], np.clip(z["mix"], 0, 1), np.clip(z["mix_fine"], 0, 1)
        self.count = z["strokes"]
        self.label, self.unit, self.col = label, unit, col
        self.end = float(self.t[-1])
        c = np.load(os.path.join(d, "colour.npz"))
        self.cv = np.interp(self.t, c["t"], c["cv"])
        above = np.where(self.cv >= EVEN)[0]
        self.even = float(self.t[above[-1] + 1]) if len(above) and above[-1] + 1 < len(self.t) else (
            float(self.t[0]) if not len(above) else None)     # from here on it stays evenly coloured

    def at(self, t):
        k = int(np.clip(np.searchsorted(self.t, t - 1e-6), 0, len(self.t) - 1))
        return k

    def reach(self, level, fine=False):
        m = self.fine if fine else self.mix
        i = np.where(m >= level)[0]
        return float(self.t[i[0]]) if len(i) else None


def shaker_icon(size):
    """A can held between two plates, in the shaker's colour."""
    ss = 4
    S = F.spx(size) * ss
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = SHAKER + (255,)
    u = S / 30
    d.rectangle((6 * u, 4 * u, 24 * u, 6 * u), fill=c)            # top plate
    d.rectangle((6 * u, 24 * u, 24 * u, 26 * u), fill=c)          # bottom plate
    d.rectangle((7 * u, 4 * u, 8 * u, 26 * u), fill=c)            # rods
    d.rectangle((22 * u, 4 * u, 23 * u, 26 * u), fill=c)
    d.rounded_rectangle((10 * u, 7 * u, 20 * u, 23 * u), 1.5 * u, outline=c, width=int(1.6 * u))   # can
    d.line((13 * u, 1 * u, 17 * u, 1 * u), fill=c, width=int(1.4 * u))
    d.line((15 * u, 1 * u, 15 * u, 4 * u), fill=c, width=int(1.2 * u))
    return im.resize((F.spx(size), F.spx(size)), Image.LANCZOS)


def chart(a, b, t, w=320, h=118):
    ss = 2
    q = ss * F.K
    im = Image.new("RGB", (int(round(w * q)), int(round(h * q))), F.PAPER)
    d = ImageDraw.Draw(im)
    lw = max(1, int(round(q)))
    x0, x1, y0, y1 = 34 * q, (w - 14) * q, 8 * q, (h - 20) * q
    total = max(a.end, b.end)
    step = 30 if total <= 150 else 60
    X = lambda s: x0 + (x1 - x0) * min(s / total, 1.0)
    Y = lambda v: y1 - (y1 - y0) * v
    d.rectangle((X(REALTIME), y0, x1, y1), fill=(244, 242, 237))       # the fast-forwarded part
    for v, lab in ((0, "0"), (0.5, "50"), (0.9, "90"), (1.0, "")):
        d.line((x0, Y(v), x1, Y(v)), fill=F.HAIR if v != 0.9 else (190, 187, 180), width=lw)
        if lab:
            F.text(d, (x0 - 6 * q, Y(v)), lab, F.font(10 * ss, "Medium"), F.MUTED, "rm")
    for s in range(0, int(total) + 1, step):
        F.text(d, (X(s), y1 + 5 * q), f"{s} s", F.font(10 * ss, "Medium"), F.MUTED, "ma")
    for side in (a, b):
        k = side.at(min(t, side.end))
        pts = [(X(side.t[j]), Y(side.mix[j])) for j in range(0, k + 1)]
        if len(pts) > 1:
            d.line(pts, fill=side.col, width=int(round(3 * q)), joint="curve")
        px, py = pts[-1]
        d.ellipse((px - 4 * q, py - 4 * q, px + 4 * q, py + 4 * q), fill=side.col, outline=F.PAPER, width=lw)
    return im.resize((F.spx(w), F.spx(h)), Image.LANCZOS)


def caption_plan(a, b, seq, start=0.0):
    """[(first frame, last frame, text)] in output frames: each caption starts at a moment in the run and stays up
    long enough to read; one at a time."""
    want = [(start + 0.0, "Pink tint on top of white paint. Both cans are cut open down the middle."),
            (start + 0.1, "Paint is like ketchup: thick when still, runny when worked hard."),
            (start + 0.2, "% mixed: how close every 2 cm cube is to a perfect mix."),
            (start + 0.3, "The finish line: the colour is even all through.")]
    if b.even is not None:
        want.append((b.even, "The shaker's paint is evenly coloured. It stops here."))
    if a.even is not None:
        mid = (max(b.even or 0, REALTIME) + a.even) / 2
        if band_ratio(a.dir, mid) > 1.5:
            want.append((mid, "The whisk's paint is still pinker near the top."))
        want.append((a.even, "The whisk's paint is evenly coloured too."))
    plan, free = [], 0
    for t, text in sorted(want):
        i0 = max(int(np.searchsorted(seq, t - 1e-6)), free)
        i1 = i0 + int(round(read_time(text, minimum=3.0) * 24))
        plan.append((i0, i1, text))
        free = i1 + 6
    return plan


def match_frame(a, b, t, pic, ff=0, winner=None, badge=0.0, caption=None):
    canvas = F.new_canvas()
    canvas.paste(pic, (0, 0))
    d = F.Draw(canvas)
    d.line((0, F.PIC_H, F.W, F.PIC_H), fill=F.HAIR, width=1)
    title, sub, clock = "PART 2", "a gallon of paint, cut open", f"{t:5.1f} s"
    tw = int(d.textlength(title, font=F.font(17, "Bold")))
    sw = int(d.textlength(sub, font=F.font(14, "Medium")))
    pw = tw + sw + 160
    px = (F.W - pw) // 2
    d.rounded_rectangle((px, 18, px + pw, 56), 19, fill=(255, 255, 255), outline=F.HAIR)
    F.text(d, (px + 20, 37), title, F.font(17, "Bold"), F.INK, "lm")
    F.text(d, (px + 20 + tw + 14, 37), sub, F.font(14, "Medium"), F.MUTED, "lm")
    F.text(d, (px + pw - 20, 37), clock, F.font(17, "SemiBold"), F.INK, "rm")
    if ff:
        lab = f"{ff}x speed"
        lw_ = d.textlength(lab, F.font(17, "Bold"))
        d.rounded_rectangle((24, 18, 24 + lw_ + 36, 56), 19, fill=(255, 255, 255), outline=F.HAIR)
        F.text(d, (42, 37), lab, F.font(17, "Bold"), F.INK, "lm")
    for cap in ([caption] if caption and winner is None else []):
        if True:
            cw = int(d.textlength(cap, font=F.font(17, "Medium")))
            d.rounded_rectangle(((F.W - cw) // 2 - 18, F.PIC_H - 52, (F.W + cw) // 2 + 18, F.PIC_H - 16), 18,
                                fill=(255, 255, 255), outline=F.HAIR)
            F.text(d, (F.W // 2, F.PIC_H - 34), cap, F.font(17, "Medium"), F.INK, "mm")
    for side_i, s in ((0, a), (1, b)):
        k = s.at(min(t, s.end))
        lose = winner is not None and winner != side_i
        ink = F.MUTED if lose and badge > 0.5 else F.INK
        tx = 34 if side_i == 0 else F.W - 34
        anc = "l" if side_i == 0 else "r"
        if s is a:
            F.paste_icon(canvas, "whisk", 30, tx, F.PIC_H + 12)
        else:
            ic = shaker_icon(30)
            canvas.paste(ic, (F.spx(tx - 30), F.spx(F.PIC_H + 12)), ic)
        F.text(d, (tx + 38 if side_i == 0 else tx - 38, F.PIC_H + 20), s.label.upper(), F.font(15, "Bold"), ink, anc + "a")
        F.text(d, (tx, F.PIC_H + 40), f"{100 * s.mix[k]:.0f}%", F.font(58, "Bold", True), ink, anc + "a")
        bw = 280
        bx0 = tx if side_i == 0 else tx - bw
        d.rounded_rectangle((bx0, F.PIC_H + 110, bx0 + bw, F.PIC_H + 118), 4, fill=F.TRACK)
        d.rounded_rectangle((bx0, F.PIC_H + 110, bx0 + max(int(bw * s.mix[k]), 8), F.PIC_H + 118), 4,
                            fill=s.col if not (lose and badge > 0.5) else (170, 168, 162))
        n = int(np.floor(s.count[k]))
        done = " (stopped)" if t > s.end + 1e-6 else ""
        even = f"   ·   evenly coloured at {s.even:.0f} s" if s.even is not None and t >= s.even - 1e-6 else ""
        F.text(d, (tx, F.PIC_H + 127), f"{n:,} {s.unit}{done}{even}", F.font(14, "Medium"), F.MUTED if not even else F.INK, anc + "a")
        if winner == side_i and badge > 0:
            wx = tx + (170 if side_i == 0 else -170)
            lab = "WINNER"
            lw_ = int(d.textlength(lab, font=F.font(15, "Bold")))
            box = (wx, F.PIC_H + 58, wx + lw_ + 28, F.PIC_H + 88) if side_i == 0 else (wx - lw_ - 28, F.PIC_H + 58, wx, F.PIC_H + 88)
            c = tuple(int(F.PAPER[q] + (s.col[q] - F.PAPER[q]) * badge) for q in range(3))
            d.rounded_rectangle(box, 15, fill=c)
            F.text(d, ((box[0] + box[2]) // 2, F.PIC_H + 73), lab, F.font(15, "Bold"), (255, 255, 255), "mm")
    ch = chart(a, b, t)
    canvas.paste(ch, (F.spx((F.W - 320) // 2), F.spx(F.PIC_H + 18)))
    F.text(d, (F.W // 2 - 160 + 34, F.PIC_H + 10), "% MIXED, 2 cm CUBES", F.font(10, "Bold"), F.MUTED, "la")
    return canvas


SCIENCE_PAINT = [("Thickness", "0.2 Pa\u00b7s brushed on, up to 20 Pa\u00b7s barely moving.", "Water is 0.001 Pa\u00b7s."),
                 ("Rule", "7.5 Pa\u00b7s \u00d7 (shear rate)^\u22120.39", "Latex paint as it is made: Hester & Squire, 1997."),
                 ("Density", "1,300 kg/m\u00b3", None),
                 ("Simulated", "56,000 drops, 4 mm across, that stick to the can", "and whisk. Mixing finer than a drop is modelled."),
                 ("Checked", "Viscosity within 0.8\u20131.1\u00d7 of an exact solution.", "Left untouched, the can stays unmixed.")]
SCIENCE_TEST = [("Can", "1 gallon: 166 mm across, 195 mm tall.", "3.67 L white base, 4 oz (118 mL) of tint on top."),
                ("Whisk", "56 mm wide, 96 mm tall, 1.5 strokes a second,", "in a spiral round the can and up and down."),
                ("Shaker", "660 shakes a minute, up to 5.8 g:", "24 mm up and down (assumed), 12 mm side to side."),
                ("Judged", "% mixed: 2 cm cubes against a perfect shuffle.", "Finish line: the colour varies by under 10%.")]


def science_card(test=True):
    """The numbers behind the film: the paint (left) and the test (right)."""
    im = F.new_canvas()
    d = F.Draw(im)
    F.text(d, (F.W // 2, 84), "The science", F.font(40, "Bold", True), F.INK, "mm")
    lab, val, sup = F.font(17, "Bold"), F.font(17, "Medium"), F.font(12, "Medium")
    cols = [(70, "THE PAINT", SCIENCE_PAINT)] + ([(670, "THE TEST", SCIENCE_TEST)] if test else [])
    for x, head, rows in cols:
        F.text(d, (x, 158), head, F.font(14, "Bold"), F.MUTED, "la")
        d.line((x, 182, x + 540, 182), fill=F.HAIR, width=1)
        y = 202
        for name, a1, a2 in rows:
            F.text(d, (x, y), name, lab, F.INK, "la")
            base, _, exp = a1.partition("^")
            F.text(d, (x + 110, y), base, val, F.INK, "la")
            if exp:
                F.text(d, (x + 110 + d.textlength(base, val) + 2, y - 5), exp, sup, F.INK, "la")
            if a2:
                F.text(d, (x + 110, y + 25), a2, val, F.MUTED, "la")
            y += 25 * (2 if a2 else 1) + 26
    return im


SKIM = 0.7                # a reference table is scanned, not read word by word: 70% of the reading time
SCIENCE_WORDS = ["The science"] + [w for r in SCIENCE_PAINT + SCIENCE_TEST for w in r if w]


def compose(args):
    F.set_scale(args.scale)
    a = Side(args.whisk, "Whisk", "strokes", WHISK)
    b = Side(args.shaker, "Paint shaker", "shakes", SHAKER)
    a.dir, b.dir = args.whisk, args.shaker
    seq = film_sequence(max(a.end, b.end))
    out = args.out
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{F.spx(F.W)}x{F.spx(F.H)}",
           "-r", str(F.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264",
           "-crf", "17", "-preset", "slow", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-color_range", "tv", "-movflags", "+faststart", out]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    st = dict(n=0, last=None)
    timeline = []

    def emit(im, rep=1):
        raw = im.tobytes()
        for _ in range(rep):
            enc.stdin.write(raw)
        st["n"] += rep
        st["last"] = im

    def begin(name, first):
        if st["last"] is not None and first is not None:
            for k in range(10):
                emit(Image.blend(st["last"], first, (k + 1) / 11))
        timeline.append([name, round(st["n"] / F.FPS, 2), 0.0])

    def end():
        timeline[-1][2] = round(st["n"] / F.FPS - timeline[-1][1], 2)

    def still(name, im, sec):
        begin(name, im)
        emit(im, int(round(sec * F.FPS)))
        end()

    blank = Image.new("RGB", (F.spx(F.W), F.spx(F.PIC_H)), (70, 72, 78))

    def pic(i):
        p = os.path.join(args.frames, f"f_{i + 1:04d}.png")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return F.picture(p)
        return blank

    # cold open: the race starts at once, with the title below it; then the data strip fades in and the race goes on
    title = ("The Mix-Off champion vs a paint shaker", "Who can tint a gallon of paint faster?")

    def teaser(i):
        im = F.new_canvas()
        im.paste(pic(i), (0, 0))
        d = F.Draw(im)
        d.line((0, F.PIC_H, F.W, F.PIC_H), fill=F.HAIR, width=1)
        F.text(d, (F.W // 2, F.PIC_H + 58), title[0], F.font(40, "Bold", True), F.INK, "mm")
        F.text(d, (F.W // 2, F.PIC_H + 114), title[1], F.font(22, "Medium"), F.MUTED, "mm")
        return im
    n_open = int(round(read_time(*title) * F.FPS))
    t90a, t90b = a.reach(0.9), b.reach(0.9)
    win = 1 if (a.even is None or (b.even is not None and b.even < a.even)) else 0
    ff = fast_forward(seq[-1])
    caps = caption_plan(a, b, seq, start=(n_open + 12) / F.FPS)
    cap_at = lambda i: next((txt for i0, i1, txt in caps if i0 <= i < i1), None)
    n_seq = max(len(seq), max(i1 for _, i1, _ in caps))        # hold the last picture if a caption runs past it
    fade = 10
    for i in range(n_seq):
        j = min(i, len(seq) - 1)
        if i == 0:
            begin("cold_open", teaser(0))
        if i == n_open:
            end()
            begin("F1", None)
        if i < n_open:
            emit(teaser(i))
            continue
        im = match_frame(a, b, seq[j], pic(j), ff=ff if seq[j] > REALTIME + 1e-6 else 0, caption=cap_at(i))
        if i < n_open + fade:
            im = Image.blend(teaser(i), im, (i - n_open + 1) / (fade + 1))
        emit(im)
    last_i = len(seq) - 1
    for k in range(12):
        emit(match_frame(a, b, seq[-1], pic(last_i), ff, win, (k + 1) / 12))
    emit(match_frame(a, b, seq[-1], pic(last_i), ff, win, 1.0), int(3.0 * F.FPS))
    end()
    fmt = lambda s: "not within the run" if s is None else (f"{s:.0f} s" if s < 90 else f"{s:.0f} s ({int(s // 60)} min {int(round(s % 60))} s)")
    lines = [("RESULT", 18, "Bold", F.MUTED, 14),
             (f"Evenly coloured: paint shaker in {fmt(b.even)}, whisk in {fmt(a.even)}.", 34, "Bold", F.INK, 26),
             (f"90% mixed (2 cm cubes): shaker in {fmt(t90b)}, whisk in {fmt(t90a)}.", 22, "Medium", F.MUTED, 0)]
    still("result", F.card(lines), card_time(lines))
    for k, card in enumerate(takeaways(a, b)):
        still(f"takeaway{k + 1}", F.card(card), card_time(card))
    # the science: the paint first, then the test joins it
    t_all = SKIM * read_time(*SCIENCE_WORDS)
    t_paint = SKIM * read_time("The science", *[w for r in SCIENCE_PAINT for w in r if w])
    half, full = science_card(test=False), science_card(test=True)
    begin("science", half)
    emit(half, int(round(t_paint * F.FPS)))
    for k in range(10):
        emit(Image.blend(half, full, (k + 1) / 11))
    emit(full, int(round((t_all - t_paint) * F.FPS)))
    end()
    end_lines = [("THE MIX-OFF", 60, "Black", F.INK, 20),
                 ("Missed the first one? Eight ways to mix dry ingredients.", 24, "Medium", F.INK, 10),
                 ("Linked in the description, with the method, code and data.", 22, "Medium", F.MUTED, 0)]
    still("end", F.card(end_lines, footer="The paint shaker is a generic design, not a real model."),
          card_time(end_lines))                         # the footer is small print, not counted
    enc.stdin.close()
    enc.wait()
    json.dump(dict(fps=F.FPS, seconds=round(st["n"] / F.FPS, 2), segments=timeline,
                   whisk=dict(final=float(a.mix[-1]), t90=t90a, even=a.even, end=a.end),
                   shaker=dict(final=float(b.mix[-1]), t90=t90b, even=b.even, end=b.end), captions=caps),
              open(os.path.splitext(out)[0] + "_timeline.json", "w"), indent=1)
    print(f"wrote {out}: {st['n'] / F.FPS:.1f} s")


def band_ratio(d, t=None):
    """Colour in the top 2 cm of paint against the bottom 2 cm at time t (default: the end), from the
    per-particle colour the picture is made from."""
    m = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "meta.npz"))
    raw = np.memmap(os.path.join(d, "positions.u16"), dtype="<u2", mode="r", shape=(m["frames"], m["n"], 3))
    k = m["frames"] - 1 if t is None else int(np.clip(np.searchsorted(z["t"], t - 1e-6), 0, m["frames"] - 1))
    P = z["box_lo"] + raw[k].astype(float) / 65535.0 * (z["box_hi"] - z["box_lo"])
    col = np.memmap(os.path.join(d, "conc.u8"), dtype=np.uint8, mode="r", shape=(m["frames"], m["n"]))[k].astype(float)
    top = np.percentile(P[:, 2], 99.5)
    share = lambda sel: col[sel].mean()
    return share(P[:, 2] > top - 0.02) / max(share(P[:, 2] < 0.02), 1e-9)


def takeaways(a, b):
    t = b.even if b.even is not None else b.end
    r = band_ratio(a.dir, t)
    return [
        [("1. Tint goes in on top, and has to get to the bottom", 36, "Bold", F.INK, 20),
         ("The shaker rolled the colour down the wall and through the whole can.", 22, "Medium", F.MUTED, 8),
         (f"When the shaker's paint was evenly coloured ({t:.0f} s), the whisk's top 2 cm", 22, "Medium", F.MUTED, 8),
         (f"still held {r:.0f} times the colour of its bottom 2 cm." if r >= 10 else
          f"still held {r:.1f} times the colour of its bottom 2 cm.", 22, "Medium", F.MUTED, 0)],
        [("2. The machine moves all of the paint at once", 36, "Bold", F.INK, 20),
         ("A whisk only moves the paint near its wires. The shaker moves the whole can,", 22, "Medium", F.MUTED, 8),
         ("at up to 6 g, so every part of the paint is pushed around from the first second.", 22, "Medium", F.MUTED, 0)]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisk", default=os.path.join(HERE, "cache", "paint", "whisk"))
    ap.add_argument("--shaker", default=os.path.join(HERE, "cache", "paint", "shaker"))
    ap.add_argument("--frames", default=os.path.join(HERE, "renders", "paint", "frames"))
    ap.add_argument("--out", default=os.path.join(HERE, "mix_off_part2_silent.mp4"))
    ap.add_argument("--scale", type=float, default=1.0)
    compose(ap.parse_args())
