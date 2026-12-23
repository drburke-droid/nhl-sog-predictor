"""
The football films' thumbnails, in the channel's studio style (youtube repo THUMBNAILS.md):
one subject, large, on black; one accent colour, on the part that matters; zero to three words
that make a claim or ask something, and one version with no words.

The subject is the film's own figure on a block of wood (blender/thumb_toy.py): Barry Sanders
for the running backs, Jerry Rice for the receivers.  The accent is his jersey's colour, taken
from the render and brightened so it holds on black.  The words' numbers come from the film's
own lists: out/alltime_<position>.csv (the top 10 since the merger) and out/ratings_<position>.csv
(each season's No. 1), and each claim is checked against them before it is drawn.

    python3 thumbs_toy.py RENDER.png [--player sanders|rice] [--out thumbnails]

Sanders: rb_toy_A.jpg ("BARRY, NOT EMMITT."), rb_toy_B.jpg ("160"), rb_toy_C.jpg (no words).
Rice: wr_toy_A.jpg ("NOT EVEN CLOSE."), wr_toy_B.jpg ("11 IN A ROW."), wr_toy_C.jpg.
All 1280x720, with <position>_toy_check_168.png: the three at 168 px wide, the size they are
judged at.
"""
import argparse
import colorsys
import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "fonts")
W, H = 1280, 720
X0, X1 = 716, 1236          # the words' column, in the black to the right of him
WHITE = (236, 236, 236)
SMALL_PX, TRACK = 27, 0.16  # the small line: size, and letter spacing in ems


def font(name, px):
    return ImageFont.truetype(os.path.join(FONTS, name), px)


def tracked(d, xy, text, f, fill, track):
    """Pillow has no letter spacing: draw a letter at a time."""
    x, y = xy
    for ch in text:
        d.text((x, y), ch, font=f, fill=fill)
        x += f.getlength(ch) + track * f.size
    return x


def tracked_len(text, f, track):
    return sum(f.getlength(ch) for ch in text) + track * f.size * (len(text) - 1)


def accent_from(im, jersey):
    """His jersey's colour in the render: the median of the strongly coloured pixels near the
    jersey's hue (the wood is browner and duller), brightened."""
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    hue = np.zeros_like(mx)
    d = np.maximum(mx - mn, 1e-6)
    r_, g_, b_ = a[..., 0], a[..., 1], a[..., 2]
    hue = np.where(mx == r_, ((g_ - b_) / d) % 6, np.where(mx == g_, (b_ - r_) / d + 2, (r_ - g_) / d + 4)) / 6
    h0 = colorsys.rgb_to_hsv(*(int(jersey[i:i + 2], 16) / 255 for i in (1, 3, 5)))[0]
    near = np.minimum(abs(hue - h0), 1 - abs(hue - h0)) < 12 / 360
    mask = near & (sat > 0.7) & (mx > 0.35)
    r, g, b = np.median(a[mask], axis=0)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h, min(s, 0.78), 0.97)), int(mask.sum())


def top_ten(position):
    rows = list(csv.DictReader(open(os.path.join(HERE, "out", f"alltime_{position}.csv"))))
    return sorted(rows, key=lambda r: -float(r["all_time"]))


def number_ones(position, since=1970):
    """Each season's No. 1 since the merger (the film's sniff test: the highest rating that season)."""
    best = {}
    for r in csv.DictReader(open(os.path.join(HERE, "out", f"ratings_{position}.csv"))):
        s = int(r["season"])
        if s >= since and (s not in best or float(r["rating"]) > float(best[s]["rating"])):
            best[s] = r
    return {s: best[s]["name"] for s in sorted(best)}


def longest_run(ones, name):
    run = top = 0
    for s in sorted(ones):
        run = run + 1 if ones[s] == name and ones.get(s - 1) == name else (1 if ones[s] == name else 0)
        top = max(top, run)
    return top


def sanders():
    """A: who's No. 1 (the titles never say).  B: his rating, the top since 1970."""
    ten = top_ten("rb")
    first, second = ten[0], ten[1]
    assert first["name"] == "Barry Sanders" and second["name"] == "Emmitt Smith", (first["name"], second["name"])
    print(f"Sanders {first['all_time']}, Smith {second['all_time']}")
    return ("rb", "Barry Sanders", "#0076b6",
            {"A": ("NO. 1 SINCE 1970", ["BARRY,", "NOT EMMITT."], 96),
             "B": ("THE TOP RATING SINCE 1970", [f"{float(first['all_time']):.0f}"], 250)})


def rice():
    """A: how far ahead he is (Moss, second, is 11 points behind; Smith was 4 behind Sanders).
    B: his run as the season's best receiver."""
    ten = top_ten("wr")
    first, second = ten[0], ten[1]
    gap = float(first["all_time"]) - float(second["all_time"])
    assert first["name"] == "Jerry Rice" and gap >= 8, (first["name"], gap)
    ones = number_ones("wr")
    n, run = sum(v == "Jerry Rice" for v in ones.values()), longest_run(ones, "Jerry Rice")
    assert run == n, (n, run)          # "in a row": every one of his seasons at No. 1 is in one run
    print(f"Rice {first['all_time']}, {second['name']} {second['all_time']} (gap {gap:.1f}); "
          f"No. 1 {n} seasons, {run} in a row")
    return ("wr", "Jerry Rice", "#aa0000",
            {"A": ("JERRY RICE, NO. 1 SINCE 1970", ["NOT EVEN", "CLOSE."], 112),
             "B": ("THE SEASON'S BEST RECEIVER", [f"{run} IN A ROW."], 112)})


PLAYERS = {"sanders": sanders, "rice": rice}


def fit(text, name, width, start):
    px = start
    while font(name, px).getlength(text) > width:
        px -= 2
    return font(name, px)


def words(base, small, big, accent, big_start):
    """A small white line over one or two big lines in the accent, set in the black on the right."""
    im = base.copy()
    d = ImageDraw.Draw(im)
    fs = font("Montserrat-SemiBold.ttf", SMALL_PX)
    while tracked_len(small, fs, TRACK) > X1 - X0 - 4:      # a long small line shrinks to the column
        fs = font("Montserrat-SemiBold.ttf", fs.size - 1)
    fb = min((fit(t, "Montserrat-ExtraBold.ttf", X1 - X0, big_start) for t in big), key=lambda f: f.size)
    lead = round(fb.size * 1.0)
    asc = fb.getbbox("H")[1]                                     # the cap's top below the line's origin
    block = SMALL_PX + round(SMALL_PX * 0.9) + lead * (len(big) - 1) + fb.getbbox("H")[3] - asc
    y = round(H * 0.41 - block / 2)
    tracked(d, (X0 + 4, y), small, fs, WHITE, TRACK)
    y += SMALL_PX + round(SMALL_PX * 0.9) - asc
    for t in big:
        d.text((X0, y), t, font=fb, fill=accent)
        y += lead
    box = (X0, round(H * 0.41 - block / 2), X0 + max(fb.getlength(t) for t in big), y - lead + fb.getbbox("H")[3])
    return im, box


def quiet(base, box):
    """How bright the render is under the words (they must sit on black)."""
    a = np.asarray(base.convert("L").crop(tuple(int(v) for v in box)), dtype=np.float32)
    return float(np.percentile(a, 99))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("render")
    ap.add_argument("--player", choices=sorted(PLAYERS), default="sanders")
    ap.add_argument("--out", default=os.path.join(HERE, "thumbnails"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = Image.open(a.render).convert("RGB").resize((W, H), Image.LANCZOS)
    position, name, jersey, texts = PLAYERS[a.player]()
    accent, n = accent_from(base, jersey)
    print(f"accent {'#%02x%02x%02x' % accent} from {n} pixels of {name}'s jersey")
    out = {}
    for k, (small, big, start) in texts.items():
        out[k], box = words(base, small, big, accent, start)
        print(f"{k}: words at {tuple(int(v) for v in box)}, render under them 99th pct {quiet(base, box):.0f}/255")
    out["C"] = base
    for k, im in out.items():
        im.save(os.path.join(a.out, f"{position}_toy_{k}.jpg"), quality=92, subsampling=0)
    # the size YouTube shows them at in a sidebar: 168 px wide
    sw, sh = 168, 94
    sheet = Image.new("RGB", (3 * sw + 4 * 12, sh + 24), (255, 255, 255))
    for i, k in enumerate("ABC"):
        sheet.paste(out[k].resize((sw, sh), Image.LANCZOS), (12 + i * (sw + 12), 12))
    sheet.save(os.path.join(a.out, f"{position}_toy_check_168.png"))
    print("wrote", ", ".join(f"{position}_toy_{k}.jpg" for k in out), f"and {position}_toy_check_168.png in", a.out)
