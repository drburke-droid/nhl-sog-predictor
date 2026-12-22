"""
The running backs' film thumbnails, in the channel's studio style (youtube repo THUMBNAILS.md):
one subject, large, on black; one accent colour, on the part that matters; zero to three words
that make a claim or ask something, and one version with no words.

The subject is the film's own Barry Sanders figure on a block of wood (blender/thumb_toy.py).
The accent is his jersey's blue, taken from the render and brightened so it holds on black.
The words' numbers come from out/alltime_rb.csv (the film's top 10 since the merger).

    python3 thumbs_toy.py RENDER.png [--out thumbnails]

Writes rb_toy_A.jpg ("BARRY, NOT EMMITT."), rb_toy_B.jpg ("160"), rb_toy_C.jpg (no words),
1280x720, and rb_toy_check_168.png: all three at 168 px wide, the size they are judged at.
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


def accent_from(im):
    """His jersey's blue in the render: the median of the strongly blue pixels, brightened."""
    a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    mx, mn = a.max(axis=2), a.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    blue = (a[..., 2] == mx) & (sat > 0.6) & (mx > 0.35) & (a[..., 2] > a[..., 0] + 0.2)
    r, g, b = np.median(a[blue], axis=0)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    return tuple(int(round(c * 255)) for c in colorsys.hsv_to_rgb(h, min(s, 0.78), 0.97)), int(blue.sum())


def top_ten():
    rows = list(csv.DictReader(open(os.path.join(HERE, "out", "alltime_rb.csv"))))
    return sorted(rows, key=lambda r: -float(r["all_time"]))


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
    ap.add_argument("--out", default=os.path.join(HERE, "thumbnails"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    base = Image.open(a.render).convert("RGB").resize((W, H), Image.LANCZOS)
    accent, n = accent_from(base)
    ten = top_ten()
    first, second = ten[0], ten[1]
    assert first["name"] == "Barry Sanders" and second["name"] == "Emmitt Smith", (first["name"], second["name"])
    rating = f"{float(first['all_time']):.0f}"
    print(f"accent {'#%02x%02x%02x' % accent} from {n} jersey pixels; Sanders {first['all_time']}, "
          f"Smith {second['all_time']}")
    out = {}
    out["A"], box_a = words(base, "NO. 1 SINCE 1970", ["BARRY,", "NOT EMMITT."], accent, 96)
    out["B"], box_b = words(base, "THE TOP RATING SINCE 1970", [rating], accent, 250)
    out["C"] = base
    for k, box in (("A", box_a), ("B", box_b)):
        print(f"{k}: words at {tuple(int(v) for v in box)}, render under them 99th pct {quiet(base, box):.0f}/255")
    for k, im in out.items():
        im.save(os.path.join(a.out, f"rb_toy_{k}.jpg"), quality=92, subsampling=0)
    # the size YouTube shows them at in a sidebar: 168 px wide
    sw, sh = 168, 94
    sheet = Image.new("RGB", (3 * sw + 4 * 12, sh + 24), (255, 255, 255))
    for i, k in enumerate("ABC"):
        sheet.paste(out[k].resize((sw, sh), Image.LANCZOS), (12 + i * (sw + 12), 12))
    sheet.save(os.path.join(a.out, "rb_toy_check_168.png"))
    print("wrote", ", ".join(f"rb_toy_{k}.jpg" for k in out), "and rb_toy_check_168.png in", a.out)
