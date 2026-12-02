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
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw

import film_compose as F
from paint_scene import film_sequence

HERE = os.path.dirname(os.path.abspath(__file__))
SHAKER = (235, 104, 52)                 # #eb6834, the machine's accent
WHISK = F.tool_rgb("whisk")
REALTIME, TOTAL, FF = 30.0, 120.0, 6


class Side:
    def __init__(self, d, label, unit, col):
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        z = np.load(os.path.join(d, "meta.npz"))
        self.t, self.mix, self.fine = z["t"], np.clip(z["mix"], 0, 1), np.clip(z["mix_fine"], 0, 1)
        self.count = z["strokes"]
        self.label, self.unit, self.col = label, unit, col
        self.end = float(self.t[-1])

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
    X = lambda s: x0 + (x1 - x0) * min(s / TOTAL, 1.0)
    Y = lambda v: y1 - (y1 - y0) * v
    d.rectangle((X(REALTIME), y0, x1, y1), fill=(244, 242, 237))       # the fast-forwarded part
    for v, lab in ((0, "0"), (0.5, "50"), (0.9, "90"), (1.0, "")):
        d.line((x0, Y(v), x1, Y(v)), fill=F.HAIR if v != 0.9 else (190, 187, 180), width=lw)
        if lab:
            F.text(d, (x0 - 6 * q, Y(v)), lab, F.font(10 * ss, "Medium"), F.MUTED, "rm")
    for s in (0, 30, 60, 90, 120):
        F.text(d, (X(s), y1 + 5 * q), f"{s} s", F.font(10 * ss, "Medium"), F.MUTED, "ma")
    for side in (a, b):
        k = side.at(min(t, side.end))
        pts = [(X(side.t[j]), Y(side.mix[j])) for j in range(0, k + 1)]
        if len(pts) > 1:
            d.line(pts, fill=side.col, width=int(round(3 * q)), joint="curve")
        px, py = pts[-1]
        d.ellipse((px - 4 * q, py - 4 * q, px + 4 * q, py + 4 * q), fill=side.col, outline=F.PAPER, width=lw)
    return im.resize((F.spx(w), F.spx(h)), Image.LANCZOS)


CAPTIONS = [(2.0, 9.0, "The shaker throws the paint up and down the can, 11 times a second."),
            (10.0, 18.0, "The tint goes in on top. The whisk spreads it across the top of the can first."),
            (19.0, 28.0, "Cut open down the middle: the flat face is the inside of the can."),
            (30.5, 38.0, "The shaker stops at 30 seconds."),
            (40.0, 70.0, "The whisk keeps going, shown at six times speed."),
            (76.0, 110.0, "Much of the colour is still in the top few centimetres.")]


def match_frame(a, b, t, pic, ff=False, winner=None, badge=0.0):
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
        lab = f"{FF}x speed"
        lw_ = d.textlength(lab, F.font(17, "Bold"))
        d.rounded_rectangle((24, 18, 24 + lw_ + 36, 56), 19, fill=(255, 255, 255), outline=F.HAIR)
        F.text(d, (42, 37), lab, F.font(17, "Bold"), F.INK, "lm")
    for t0, t1, cap in CAPTIONS:
        if t0 <= t <= t1 and winner is None:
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
        done = " (stopped)" if s is b and t > s.end + 1e-6 else ""
        F.text(d, (tx, F.PIC_H + 127), f"{n:,} {s.unit}{done}", F.font(14, "Medium"), F.MUTED, anc + "a")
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


def viscosity_card():
    """Paint's thickness against how hard it is worked: Hester & Squire (1997) Table 1 and the model's power law."""
    im = F.new_canvas()
    d = F.Draw(im)
    F.text(d, (F.W // 2, 60), "Paint is not powder", F.font(40, "Bold", True), F.INK, "mm")
    F.text(d, (F.W // 2, 104), "It is a thick liquid that gets thinner the harder it is worked.", F.font(21, "Medium"), F.MUTED, "mm")
    ss = 2
    q = ss * F.K
    w, h = 640, 420
    cim = Image.new("RGB", (int(w * q), int(h * q)), F.PAPER)
    cd = ImageDraw.Draw(cim)
    x0, x1, y0, y1 = 96 * q, (w - 24) * q, 16 * q, (h - 64) * q
    lx = lambda r: x0 + (x1 - x0) * (math.log10(r) + 1) / 5          # 0.1 .. 10,000 /s
    ly = lambda v: y1 - (y1 - y0) * (math.log10(v) - 2) / 3.2         # times water, 100 .. ~160,000
    for v in (1e2, 1e3, 1e4, 1e5):
        cd.line((x0, ly(v), x1, ly(v)), fill=F.HAIR, width=max(1, int(q)))
        F.text(cd, (x0 - 8 * q, ly(v)), f"{int(v):,}x", F.font(12 * ss, "Medium"), F.MUTED, "rm")
    for r, lab in ((0.1, "0.1"), (1, "1"), (10, "10"), (100, "100"), (1000, "1,000"), (1e4, "10,000")):
        F.text(cd, (lx(r), y1 + 8 * q), lab, F.font(12 * ss, "Medium"), F.MUTED, "ma")
    F.text(cd, ((x0 + x1) / 2, y1 + 32 * q), "How fast the paint is being sheared (per second)", F.font(13 * ss, "Medium"), F.MUTED, "ma")
    rs = np.logspace(-1, 4, 60)                       # the simulation's paint, as times water (1 mPa s)
    eta = np.clip(7.5 * rs ** (0.61 - 1), 0.1, 20.0) / 1e-3
    cd.line([(lx(r), ly(e)) for r, e in zip(rs, eta)], fill=WHISK, width=int(3 * q), joint="curve")
    for r, lo, hi in ((1, 5000, 10000), (1e4, 100, 300)):          # ranges (1 poise = 100x water)
        cd.line((lx(r), ly(lo), lx(r), ly(hi)), fill=F.INK, width=int(3 * q))
        for v in (lo, hi):
            cd.line((lx(r) - 6 * q, ly(v), lx(r) + 6 * q, ly(v)), fill=F.INK, width=int(2 * q))
    for r, v in ((0.1, 50000), (20, 2500)):                          # "more than": dot with an arrow up
        cd.ellipse((lx(r) - 5 * q, ly(v) - 5 * q, lx(r) + 5 * q, ly(v) + 5 * q), fill=F.INK)
        cd.line((lx(r), ly(v), lx(r), ly(v) - 24 * q), fill=F.INK, width=int(2 * q))
        cd.polygon([(lx(r) - 5 * q, ly(v) - 20 * q), (lx(r) + 5 * q, ly(v) - 20 * q), (lx(r), ly(v) - 30 * q)], fill=F.INK)
    lab = F.font(12 * ss, "SemiBold")
    F.text(cd, (lx(0.1) + 12 * q, ly(50000) - 10 * q), "in the can", lab, F.INK, "lm")
    F.text(cd, (lx(1) + 12 * q, ly(10000) - 4 * q), "levelling on the wall", lab, F.INK, "lm")
    F.text(cd, (lx(20) + 12 * q, ly(2500) - 22 * q), "loading the brush", lab, F.INK, "lm")
    F.text(cd, (lx(1e4) - 14 * q, ly(300) - 14 * q), "brushing on", lab, F.INK, "rb")
    im.paste(cim.resize((F.spx(w), F.spx(h)), Image.LANCZOS), (F.spx(60), F.spx(146)))
    x = 740
    for i, (head, body) in enumerate((("Thicker than water", "Viscosity, as a multiple of water's."),
                                      ("Black: what latex paint is made to be", "Hester & Squire, Journal of Coatings\nTechnology, 1997, Table 1."),
                                      ("Blue: the simulation's paint", "A shear-thinning law through those\nvalues. Checked against an exact\nsolution to within 20%."))):
        F.text(d, (x, 190 + i * 110), head, F.font(20, "Bold"), F.INK, "la")
        for j, line in enumerate(body.split("\n")):
            F.text(d, (x, 222 + i * 110 + j * 24), line, F.font(17, "Medium"), F.MUTED, "la")
    return im


def setup_card():
    im = F.new_canvas()
    d = F.Draw(im)
    F.text(d, (F.W // 2, 64), "The test", F.font(40, "Bold", True), F.INK, "mm")
    rows = [("A gallon can", "3.67 litres of white base, plus a 4 oz shot of colourant in the middle of the top,\nthe way a paint store tints it. About 56,000 simulated drops of paint."),
            ("The whisk", "The Mix-Off's champion, full size. 1.5 strokes a second in a spiral that\nsweeps the whole can, and up and down from the bottom to the surface."),
            ("The paint shaker", "Clamps the sealed can and shakes it 660 times a minute,\n24 mm up and down and 12 mm side to side."),
            ("How it is scored", "The can is cut into 2 cm cubes and the colourant counted in each.\n100% means every cube matches a perfect shuffle.")]
    y = 140
    for head, body in rows:
        F.text(d, (150, y), head, F.font(22, "Bold"), F.INK, "la")
        for j, line in enumerate(body.split("\n")):
            F.text(d, (430, y + 2 + j * 26), line, F.font(18, "Medium"), F.MUTED, "la")
        y += 118
    F.paste_icon(im, "whisk", 44, 92, 252)
    ic = shaker_icon(44)
    im.paste(ic, (F.spx(92), F.spx(370)), ic)
    return im


def compose(args):
    F.set_scale(args.scale)
    a = Side(args.whisk, "Whisk", "strokes", WHISK)
    b = Side(args.shaker, "Paint shaker", "shakes", SHAKER)
    seq = film_sequence(None, REALTIME, TOTAL, FF)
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
        if st["last"] is not None:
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

    # cold open: the first seconds of the shaker, under the question
    def teaser(i):
        im = F.new_canvas()
        im.paste(pic(i), (0, 0))
        d = F.Draw(im)
        d.line((0, F.PIC_H, F.W, F.PIC_H), fill=F.HAIR, width=1)
        F.text(d, (F.W // 2, F.PIC_H + 58), "The Mix-Off's champion against a paint shaker", F.font(40, "Bold", True), F.INK, "mm")
        F.text(d, (F.W // 2, F.PIC_H + 114), "Part 2: tinting a gallon of paint.", F.font(22, "Medium"), F.MUTED, "mm")
        return im
    begin("cold_open", teaser(24))
    for i in range(24, 120):
        emit(teaser(i))
    end()
    still("paint", viscosity_card(), 6.0)
    still("setup", setup_card(), 6.5)
    # the match
    t90a, t90b = a.reach(0.9), b.reach(0.9)
    win = 1 if (b.mix[-1] > a.mix[-1]) else 0
    first = match_frame(a, b, 0.0, pic(0))
    begin("F1", first)
    emit(first, 18)
    for i, t in enumerate(seq):
        emit(match_frame(a, b, t, pic(i), ff=t > REALTIME + 1e-6))
    last_i = len(seq) - 1
    for k in range(12):
        emit(match_frame(a, b, seq[-1], pic(last_i), True, win, (k + 1) / 12))
    emit(match_frame(a, b, seq[-1], pic(last_i), True, win, 1.0), int(2.2 * F.FPS))
    end()
    fmt = lambda s: "never" if s is None else f"{s:.0f} s"
    lines = [("RESULT", 18, "Bold", F.MUTED, 14),
             (f"Paint shaker {100 * b.mix[-1]:.0f}% after {b.end:.0f} s.  Whisk {100 * a.mix[-1]:.0f}% after {a.end:.0f} s.", 34, "Bold", F.INK, 26),
             (f"Time to 90% mixed: shaker {fmt(t90b)}, whisk {fmt(t90a)}.", 22, "Medium", F.MUTED, 0)]
    still("result", F.card(lines), 5.0)
    for k, card in enumerate(takeaways(args.whisk, a)):
        still(f"takeaway{k + 1}", F.card(card), 5.0)
    still("caveats", F.card(CAVEATS), 5.0)
    still("end", F.card([("THE MIX-OFF  ·  PART 2", 60, "Black", F.INK, 20),
                         ("Method, code and data are linked in the description.", 22, "Medium", F.MUTED, 0)],
                        footer="Kitchen Inc is a made-up brand. The shaker is a generic design, not a real model."), 3.0)
    enc.stdin.close()
    enc.wait()
    json.dump(dict(fps=F.FPS, seconds=round(st["n"] / F.FPS, 2), segments=timeline,
                   whisk=dict(final=float(a.mix[-1]), t90=t90a, t90_fine=a.reach(0.9, True)),
                   shaker=dict(final=float(b.mix[-1]), t90=t90b, t90_fine=b.reach(0.9, True))),
              open(os.path.splitext(out)[0] + "_timeline.json", "w"), indent=1)
    print(f"wrote {out}: {st['n'] / F.FPS:.1f} s")


def band_ratio(d):
    """Colourant share in the top 2 cm of paint against the bottom 2 cm, in a run's last frame."""
    m = json.load(open(os.path.join(d, "meta.json")))
    z = np.load(os.path.join(d, "meta.npz"))
    raw = np.memmap(os.path.join(d, "positions.u16"), dtype="<u2", mode="r", shape=(m["frames"], m["n"], 3))
    P = z["box_lo"] + raw[-1].astype(float) / 65535.0 * (z["box_hi"] - z["box_lo"])
    col = z["colourant"]
    top = np.percentile(P[:, 2], 99.5)
    share = lambda sel: col[sel].mean()
    return share(P[:, 2] > top - 0.02) / max(share(P[:, 2] < 0.02), 1e-9)


def takeaways(whisk_dir, a):
    r = band_ratio(whisk_dir)
    return [
        [("1. Tint goes in on top, and has to get to the bottom", 36, "Bold", F.INK, 20),
         ("The shaker rolled the colour down the wall and through the whole can.", 22, "Medium", F.MUTED, 8),
         (f"After {a.end:.0f} seconds of whisking, the top 2 cm still held {r:.0f} times the colour of the bottom 2 cm.", 22, "Medium", F.MUTED, 0)],
        [("2. The machine moves all of the paint at once", 36, "Bold", F.INK, 20),
         ("A whisk only moves the paint near its wires. The shaker moves the whole can,", 22, "Medium", F.MUTED, 8),
         ("at up to 6 g, so every part of the paint is pushed around from the first second.", 22, "Medium", F.MUTED, 0)]]


CAVEATS = [("What this is, and is not", 34, "Bold", F.INK, 18),
           ("Paint is a liquid with measured, shear-thinning thickness, simulated as 56,000 drops 4 mm across.", 19, "Medium", F.MUTED, 8),
           ("The shaker's 660 shakes a minute is just under retail listings (680 to 710); its 24 mm stroke is our assumption.", 19, "Medium", F.MUTED, 8),
           ("Colour on screen is averaged over 2 cm, the scoring scale. Left untouched, the simulated can stays at 0%.", 19, "Medium", F.MUTED, 0)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--whisk", default=os.path.join(HERE, "cache", "paint", "whisk"))
    ap.add_argument("--shaker", default=os.path.join(HERE, "cache", "paint", "shaker"))
    ap.add_argument("--frames", default=os.path.join(HERE, "renders", "paint", "frames"))
    ap.add_argument("--out", default=os.path.join(HERE, "mix_off_part2_silent.mp4"))
    ap.add_argument("--scale", type=float, default=1.0)
    compose(ap.parse_args())
