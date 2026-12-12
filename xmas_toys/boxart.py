"""
The boxes: a front for every toy in the race, drawn, in the manner of a toy carton of its day.  No maker's
logo and no copy of a real package: the toy's name in a period typeface, its colour, a simple drawing of the
toy (icons.py), and a starburst with the year it came out.

    python3 xmas_toys/boxart.py          -> out/boxes/<id>.png (front, 300 px per 0.1 m) and out/boxes/sizes.json

sizes.json gives each box's height and depth in metres (every box is BOX_W wide, so a row's length counts).
"""
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
import sys
sys.path.insert(0, str(ROOT))
import icons  # noqa: E402

BOX_W = 0.115                 # m, every box
PX = 3000                     # px per m
SIZES = {                     # category -> (height, depth) in m
    "doll": (0.27, 0.07), "plush": (0.22, 0.10), "figure": (0.22, 0.05), "vehicle": (0.15, 0.05),
    "game": (0.20, 0.06), "puzzle": (0.13, 0.11), "craze": (0.17, 0.08), "electronic-toy": (0.19, 0.09),
    "construction": (0.19, 0.08), "outdoor": (0.25, 0.05), "craft": (0.18, 0.07),
}
DEFAULT = (0.18, 0.08)
FONTS = ["AlfaSlabOne-Regular.ttf", "Anton-Regular.ttf", "Graduate-Regular.ttf"]


def font(name, size):
    return ImageFont.truetype(str(ROOT / "fonts" / name), size)


def fit(d, text, name, size, width):
    while size > 10 and d.textlength(text, font=font(name, size)) > width:
        size -= 2
    return font(name, size)


def tint(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c)


def contrast(c):
    return (250, 246, 236) if sum(c) < 420 else (34, 28, 26)


def starburst(d, cx, cy, r, colour, points=14):
    pts = []
    for i in range(points * 2):
        a = math.pi * i / points
        rr = r if i % 2 == 0 else r * 0.72
        pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    d.polygon(pts, fill=colour)


def front(toy, size):
    """The box front as an image, w x h px."""
    w, h = size
    rng = random.Random(toy["id"])
    col = tuple(toy["colour"])
    ink = contrast(col)
    im = Image.new("RGB", (w, h), col)
    d = ImageDraw.Draw(im)
    era = toy.get("launch", 1980)
    # a border and a band for the name, styled by decade
    edge = max(4, w // 40)
    d.rectangle([edge, edge, w - edge - 1, h - edge - 1], outline=tint(col, 0.55), width=edge)
    band_h = int(h * 0.22)
    band_col = (250, 244, 226) if era < 1975 else tint(col, 0.45)
    band_ink = tint(col, 0.5) if era < 1975 else (255, 250, 240)
    d.rectangle([edge * 2, edge * 2, w - edge * 2, edge * 2 + band_h], fill=band_col)
    name = toy["name"]
    fn = FONTS[0] if era < 1965 else (FONTS[2] if era < 1985 else FONTS[1])
    f = fit(d, name, fn, int(band_h * 0.62), w - edge * 6)
    d.text((w / 2, edge * 2 + band_h / 2), name, font=f, fill=band_ink, anchor="mm")
    # the toy itself, drawn
    pic = (edge * 3, edge * 3 + band_h, w - edge * 3, h - edge * 3 - int(h * 0.10))
    if toy.get("category") == "doll":       # a window in the box
        d.rounded_rectangle(pic, radius=w // 12, fill=tint(col, 1.35), outline=tint(col, 0.6), width=edge)
    icons.draw(im, toy, pic, ink if toy.get("category") != "doll" else tint(col, 0.35))
    d = ImageDraw.Draw(im)
    # the starburst: the year it came out
    r = w * 0.16
    cx, cy = w - r * 0.95, h - r * 1.05
    starburst(d, cx, cy, r, (255, 214, 40) if col[0] < 200 or col[1] > 150 else (255, 250, 230))
    d.text((cx, cy - r * 0.18), "NEW!", font=font("Anton-Regular.ttf", int(r * 0.42)), fill=(200, 30, 30), anchor="mm")
    d.text((cx, cy + r * 0.25), str(toy["launch"]), font=font("Anton-Regular.ttf", int(r * 0.36)),
           fill=(40, 30, 20), anchor="mm")
    return im


def main():
    data = json.loads((OUT / "toys.json").read_text())
    (OUT / "boxes").mkdir(parents=True, exist_ok=True)
    sizes = {}
    for t in data["toys"]:
        hgt, dep = SIZES.get(t.get("category"), DEFAULT)
        sizes[t["id"]] = {"w": BOX_W, "h": hgt, "d": dep}
        front(t, (int(BOX_W * PX), int(hgt * PX))).save(OUT / "boxes" / f"{t['id']}.png")
    (OUT / "boxes" / "sizes.json").write_text(json.dumps(sizes, indent=1))
    print(f"{len(sizes)} box fronts in out/boxes/")


if __name__ == "__main__":
    main()
