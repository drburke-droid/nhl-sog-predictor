"""
The textures the scene needs for its cards and its money:

    out/faces/<id>.png          each card's face, 400 x 560: the real scan from faces_in/<id>.(jpg|png|webp) when
                                there is one (cropped to the card and straightened by eye beforehand), otherwise a
                                placeholder in the style of the card's era, marked NO SCAN YET
    out/faces_wanted.csv        the cards still without a scan, most important first (finale, beats, value)
    out/tents/<id>.png          the price tent that pops up when the card drops out: its price in marker on a
                                fluorescent card-show sticker
    out/assets/bill_top.png     the top bill of a stack: a plain green note with "100" in its corners. Not a
                                copy of real currency: the film never needs one, and should not show one.

    python last_card/faces.py
"""
import csv
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
FONTS = ROOT / "fonts"
W, H = 400, 560

SPORT_COLOURS = {"baseball": (178, 34, 34), "basketball": (224, 110, 20), "football": (34, 94, 52),
                 "hockey": (24, 66, 150), "soccer": (20, 120, 110), "other": (110, 60, 140)}


def font(name, size):
    return ImageFont.truetype(str(FONTS / name), size)


def fit(draw, text, name, size, width):
    f = font(name, size)
    while draw.textlength(text, font=f) > width and size > 10:
        size -= 2
        f = font(name, size)
    return f


def silhouette(d, box, colour):
    """A plain head-and-shoulders figure: a stand-in for the photo."""
    x0, y0, x1, y1 = box
    cx, w, h = (x0 + x1) / 2, x1 - x0, y1 - y0
    d.ellipse([cx - w * 0.16, y0 + h * 0.18, cx + w * 0.16, y0 + h * 0.18 + w * 0.36], fill=colour)
    d.rounded_rectangle([cx - w * 0.36, y0 + h * 0.18 + w * 0.40, cx + w * 0.36, y1 + 30], radius=int(w * 0.18), fill=colour)


def placeholder(c):
    rng = random.Random(c["id"])
    year = c["year"]
    sport = SPORT_COLOURS.get(c["sport"], SPORT_COLOURS["other"])
    last = c["label"][0]
    head = f"{c['season']} {c['set']}" + (f"  #{c['number']}" if c["number"] else "")
    var = "" if c["variant"] == "Base" else c["variant"]
    if year < 1948:                     # tobacco, caramel and gum cards: cream, a tinted portrait, a caption
        border, field, ink = (236, 226, 200), (196, 176, 140), (60, 40, 24)
        im = Image.new("RGB", (W, H), border)
        d = ImageDraw.Draw(im)
        d.rectangle([22, 22, W - 22, H - 92], fill=field)
        silhouette(d, (22, 60, W - 22, H - 92), (120, 96, 70))
        d.rectangle([0, H - 92, W, H], fill=border)
        f = fit(d, last, "Graduate-Regular.ttf", 40, W - 60)
        d.text((W / 2, H - 64), last, font=f, fill=ink, anchor="mm")
    elif year < 1980:                   # white border, colour photo, a banner with the name
        im = Image.new("RGB", (W, H), (246, 244, 236))
        d = ImageDraw.Draw(im)
        sky = tuple(min(255, int(v * 0.5 + 120)) for v in sport)
        d.rectangle([24, 24, W - 24, H - 24], fill=sky)
        silhouette(d, (24, 60, W - 24, H - 24), (70, 60, 56))
        d.rectangle([24, H - 112, W - 24, H - 56], fill=sport)
        f = fit(d, last, "AlfaSlabOne-Regular.ttf", 42, W - 80)
        d.text((W / 2, H - 84), last, font=f, fill=(255, 250, 235), anchor="mm")
    elif year < 2000:                   # coloured frame, a nameplate across the bottom
        im = Image.new("RGB", (W, H), sport)
        d = ImageDraw.Draw(im)
        d.rectangle([20, 20, W - 20, H - 20], fill=(250, 250, 250))
        d.rectangle([30, 30, W - 30, H - 104], fill=(150, 170, 190))
        silhouette(d, (30, 70, W - 30, H - 104), (60, 64, 72))
        d.rectangle([20, H - 100, W - 20, H - 20], fill=sport)
        f = fit(d, last, "Anton-Regular.ttf", 54, W - 70)
        d.text((W / 2, H - 60), last, font=f, fill="white", anchor="mm")
    else:                               # chrome: dark frame, a sheen, the name small
        im = Image.new("RGB", (W, H), (20, 20, 26))
        d = ImageDraw.Draw(im)
        for i in range(H):
            t = i / H
            col = tuple(int(40 + 60 * math.sin(t * 6 + k) ** 2 + 0.25 * sport[k]) for k in range(3))
            d.line([(18, i), (W - 18, i)], fill=col)
        silhouette(d, (18, 60, W - 18, H - 90), (24, 24, 30))
        f = fit(d, last, "Anton-Regular.ttf", 46, W - 70)
        d.text((W / 2, H - 56), last, font=f, fill=(235, 235, 240), anchor="mm")
    if var:   # a parallel: a gold frame
        d.rectangle([6, 6, W - 6, H - 6], outline=(214, 172, 60), width=8)
        fv = fit(d, var.upper(), "Inter-SemiBold.otf", 20, W - 60)
        d.text((W / 2, 46), var.upper(), font=fv, fill=(214, 172, 60), anchor="mm",
               stroke_width=2, stroke_fill=(20, 20, 20))
    fh = fit(d, head.upper(), "Inter-SemiBold.otf", 18, W - 50)
    d.text((W / 2, H - 14 if year >= 1980 else 12), head.upper(), font=fh, fill=(30, 30, 30) if year < 1980 else "white",
           anchor="md" if year >= 1980 else "ma", stroke_width=1 if year >= 1980 else 0, stroke_fill=(0, 0, 0))
    # the warning: this is not the real card
    tag = Image.new("RGBA", (300, 40), (0, 0, 0, 0))
    td = ImageDraw.Draw(tag)
    td.rectangle([0, 0, 299, 39], fill=(255, 255, 255, 200), outline=(200, 0, 0, 255), width=3)
    td.text((150, 20), "NO SCAN YET", font=font("Inter-SemiBold.otf", 24), fill=(200, 0, 0, 255), anchor="mm")
    tag = tag.rotate(90, expand=True)
    im.paste(tag, (W - 52, 120), tag)
    return im


def real_scan(c):
    """The card's own scan, cropped to the card beforehand.  A scan near the modern card's shape (2.5 x 3.5 in)
    fills the face; an older card of another shape (a T206 is 1 7/16 x 2 5/8 in, a Goudey 2 3/8 x 2 7/8) is
    never cropped, which would cut its caption off: it stands whole, at its true size against the modern card's,
    on the dark backing of the holder it sits in."""
    for ext in ("png", "jpg", "jpeg", "webp"):
        p = ROOT / "faces_in" / f"{c['id']}.{ext}"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        w, h = im.size
        if abs((w / h) / (W / H) - 1) < 0.06:
            return im.resize((W, H), Image.LANCZOS)
        size = SCAN_SIZE_IN.get(c["id"])
        if size:                                  # true size, against the 2.5 x 3.5 in face
            fw, fh = W * size[0] / 2.5, H * size[1] / 3.5
            k = min(fw / w, fh / h)
        else:                                     # size unknown: as large as the face allows
            k = min(W * 0.94 / w, H * 0.94 / h)
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
        face = Image.new("RGB", (W, H), (34, 32, 30))
        face.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
        return face
    return None


def scan_sizes():
    """faces_in/sources.csv: where each scan came from, its licence and the card's size in inches."""
    out = {}
    p = ROOT / "faces_in" / "sources.csv"
    if p.exists():
        for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
            if r.get("width_in") and r.get("height_in"):
                out[r["id"]] = (float(r["width_in"]), float(r["height_in"]))
    return out


SCAN_SIZE_IN = scan_sizes()


def slab_label(c):
    """The graded slab's label: a plain cream label (no grader's trade dress) naming the card and its grade."""
    im = Image.new("RGB", (480, 132), (238, 233, 220))
    d = ImageDraw.Draw(im)
    d.rectangle([3, 3, 476, 128], outline=(120, 30, 24), width=4)
    head = f"{c['season']} {c['set']}" + (f" #{c['number']}" if c["number"] else "")
    f1 = fit(d, head.upper(), "Inter-SemiBold.otf", 26, 300)
    d.text((16, 34), head.upper(), font=f1, fill=(30, 26, 22), anchor="lm")
    f2 = fit(d, c["player"].upper(), "Inter-SemiBold.otf", 26, 300)
    d.text((16, 70), c["player"].upper(), font=f2, fill=(30, 26, 22), anchor="lm")
    var = "" if c["variant"] == "Base" else c["variant"].upper()
    if var:
        f3 = fit(d, var, "Inter-SemiBold.otf", 20, 300)
        d.text((16, 104), var, font=f3, fill=(90, 70, 40), anchor="lm")
    grade = (c.get("grade") or "").upper()
    grade = grade if grade and grade not in ("RAW", "NOT STATED") else "GRADED"
    f4 = fit(d, grade, "Anton-Regular.ttf", 54, 140)
    d.text((400, 66), grade, font=f4, fill=(120, 30, 24), anchor="mm")
    return im


def money_text(v):
    return f"${v:,.2f}" if v < 100 else f"${v:,.0f}"


def tent(c):
    """A fluorescent orange card-show price sticker with the price in black marker."""
    rng = random.Random(c["id"] + "tent")
    im = Image.new("RGB", (320, 160), (255, 106, 28))
    d = ImageDraw.Draw(im)
    for _ in range(400):   # the sticker's grain
        x, y = rng.randrange(320), rng.randrange(160)
        d.point((x, y), fill=(255, 90 + rng.randrange(40), 20 + rng.randrange(30)))
    text = money_text(c["value"])
    f = fit(d, text, "Anton-Regular.ttf", 92, 280)
    d.text((160 + rng.uniform(-4, 4), 84 + rng.uniform(-3, 3)), text, font=f, fill=(18, 14, 12), anchor="mm")
    return im.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=(255, 106, 28)).filter(ImageFilter.GaussianBlur(0.6))


def bill_top():
    """Plain and stylized on purpose: green on pale paper, a blank oval, "100" in the corners."""
    w, h = 1024, 435
    im = Image.new("RGB", (w, h), (214, 222, 204))
    d = ImageDraw.Draw(im)
    rng = random.Random(7)
    for _ in range(9000):
        x, y = rng.randrange(w), rng.randrange(h)
        g = rng.randrange(-14, 14)
        d.point((x, y), fill=(196 + g, 210 + g, 190 + g))
    ink = (52, 92, 70)
    d.rectangle([18, 18, w - 18, h - 18], outline=ink, width=10)
    d.rectangle([40, 40, w - 40, h - 40], outline=ink, width=3)
    d.ellipse([w / 2 - 120, h / 2 - 150, w / 2 + 120, h / 2 + 150], outline=ink, width=8, fill=(204, 214, 194))
    f = font("AlfaSlabOne-Regular.ttf", 74)
    for (x, y) in ((110, 92), (w - 110, 92), (110, h - 92), (w - 110, h - 92)):
        d.text((x, y), "100", font=f, fill=ink, anchor="mm")
    f2 = font("Graduate-Regular.ttf", 34)
    d.text((w / 2, 66), "ONE HUNDRED", font=f2, fill=ink, anchor="mm")
    return im.filter(ImageFilter.GaussianBlur(0.8))


def main():
    story = json.loads((OUT / "story.json").read_text())
    for sub in ("faces", "tents", "assets", "labels"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    beat_ids = [cid for b in story["beats"] for cid in b["cards"]]
    real = 0
    wanted = []
    for c in story["cards"]:
        im = real_scan(c)
        if im is None:
            im = placeholder(c)
            prio = (0 if c["id"] == story["winner"] else 1 if c["id"] in beat_ids else 2, -c["value"])
            wanted.append((prio, c))
        else:
            real += 1
        im.save(OUT / "faces" / f"{c['id']}.png")
        tent(c).save(OUT / "tents" / f"{c['id']}.png")
        if c["value"] >= 1000:
            slab_label(c).save(OUT / "labels" / f"{c['id']}.png")
    bill_top().save(OUT / "assets" / "bill_top.png")
    wanted.sort(key=lambda t: t[0])
    with open(OUT / "faces_wanted.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "why", "season", "set", "number", "player", "variant", "value_usd"])
        for (p, _), c in wanted:
            w.writerow([c["id"], ["the winner", "a beat", "the field"][p], c["season"], c["set"], c["number"],
                        c["player"], c["variant"], c["value"]])
    print(f"{len(story['cards'])} faces: {real} real scans, {len(wanted)} placeholders (out/faces_wanted.csv)")


if __name__ == "__main__":
    main()
