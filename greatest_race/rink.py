"""
Paint the rink surface of the board: a rink stretched so that its length is
the rating scale.  Goal line at 0, blue lines, the red line at 100 (the
league's elite), the far goal line at 200, faceoff circles, and a ruler
along the near edge.

    python greatest_race/rink.py   ->  out/assets/rink.png

The image covers the board top from X0 to X1 (metres along the grooves) and
Y0 to Y1 (across); build_scene.py maps it with the same numbers.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "out" / "assets"
FONTS = ROOT / "fonts"

SCALE = 0.006                         # metres per rating point (race.py)
X0, X1 = -0.10, 1.30                  # board extent along the grooves
Y0, Y1 = -0.355, 0.355                # and across (build_scene.py: same)
PX = 4000                             # pixels per metre
RED, BLUE, INK = (196, 32, 44), (30, 70, 160), (52, 48, 46)


def main():
    w, h = int((X1 - X0) * PX), int((Y1 - Y0) * PX)
    rng = np.random.default_rng(3)
    # warm off-white enamel with a little low-frequency mottling
    lo = rng.normal(0, 1, (h // 64 + 2, w // 64 + 2))
    lo = np.asarray(Image.fromarray(((lo - lo.min()) / (np.ptp(lo)) * 255).astype(np.uint8))
                    .resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
    base = np.array([236, 231, 218], np.float32)
    img = base[None, None, :] * (0.975 + 0.035 * lo[..., None])
    img += rng.normal(0, 1.2, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)

    def X(rating):                     # rating -> pixel column
        return (rating * SCALE - X0) * PX

    def Y(y):                          # metres across -> pixel row (row 0 = far side, +y)
        return (Y1 - y) * PX

    def vline(rating, width_m, color):
        x = X(rating)
        d.rectangle([x - width_m * PX / 2, 0, x + width_m * PX / 2, h], fill=color)

    def circle(rating, y, r_m, color, width_m, fill=None):
        cx, cy, r = X(rating), Y(y), r_m * PX
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=int(width_m * PX), fill=fill)

    # creases (filled pale blue, red outline), then lines over them
    for g, sgn in ((0, 1), (200, -1)):
        r = 0.04 * PX
        cx, cy = X(g), Y(0)
        box = [cx - r, cy - r, cx + r, cy + r]
        start, end = (-90, 90) if sgn > 0 else (90, 270)
        d.pieslice(box, start, end, fill=(170, 205, 235), outline=RED, width=int(0.0012 * PX))
    vline(0, 0.0016, RED)
    vline(200, 0.0016, RED)
    vline(72, 0.0065, BLUE)
    vline(128, 0.0065, BLUE)
    vline(100, 0.0065, RED)
    circle(100, 0, 0.09, BLUE, 0.0013)
    circle(100, 0, 0.006, BLUE, 0.001, fill=BLUE)
    for rx in (31, 169):
        for ry in (-0.15, 0.15):
            circle(rx, ry, 0.08, RED, 0.0013)
            circle(rx, ry, 0.0075, RED, 0.001, fill=RED)
    for rx in (80, 120):
        for ry in (-0.15, 0.15):
            circle(rx, ry, 0.0075, RED, 0.001, fill=RED)

    # ruler along the near edge: a tick every 10, a number every 20
    f = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(0.014 * PX))
    fs = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), int(0.0075 * PX))
    y_edge = Y(Y0)
    for v in range(0, 211, 5):
        x = X(v)
        long = v % 10 == 0
        d.rectangle([x - 0.0006 * PX, y_edge - (0.034 if long else 0.028) * PX, x + 0.0006 * PX,
                     y_edge - 0.022 * PX], fill=INK)
        if v % 20 == 0 and v <= 200:
            d.text((x, y_edge - 0.0365 * PX), str(v), font=f, fill=INK, anchor="mb")
    d.text((X(100) + 0.006 * PX, y_edge - 0.0235 * PX), "LEAGUE ELITE", font=fs, fill=RED, anchor="lb")
    d.text((X(200) + 0.004 * PX, y_edge - 0.0235 * PX), "GOAL", font=fs, fill=RED, anchor="lb")
    # a soft edge of grime toward the boards
    a = np.asarray(im).astype(np.float32)
    yy = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None] / PX
    xx = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :] / PX
    grime = np.clip(1 - np.minimum(yy, xx) / 0.02, 0, 1) ** 2 * 0.10
    a *= (1 - grime[..., None])
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
    ASSETS.mkdir(parents=True, exist_ok=True)
    im.save(ASSETS / "rink.png")
    print(f"rink.png {w}x{h}")


ADS = [  # (text, background, ink) - period rink-board advertising, carrying the title and the legend
    ("THE GREATEST OF THEIR DAY", (196, 32, 44), (246, 238, 220)),
    ("NHL SKATERS \u00b7 1917\u20132026", (246, 238, 220), (24, 44, 110)),
    ("DOMINANCE RATING \u00b7 4-SEASON AVERAGE", (30, 70, 160), (246, 238, 220)),
    ("100 = THE LEAGUE'S ELITE", (246, 238, 220), (196, 32, 44)),
    ("PACE VS. THE NEXT BEST, ERA BY ERA", (242, 194, 40), (28, 24, 22)),
]
AD_W, AD_H = 0.17, 0.019              # one panel, metres (the far boards are 0.022 tall)


def boards_ads():
    """A strip of panels for the inside of the far boards."""
    ppm = 6000
    length = (X1 - X0) - 0.10
    n = int(length / AD_W)
    w, h = int(n * AD_W * ppm), int(AD_H * ppm)
    im = Image.new("RGB", (w, h), (246, 238, 220))
    d = ImageDraw.Draw(im)
    pw = w // n
    for i in range(n):
        text, bg, ink = ADS[i % len(ADS)]
        x0 = i * pw
        d.rectangle([x0, 0, x0 + pw, h], fill=bg)
        size = int(h * 0.62)
        while size > 10:
            f = ImageFont.truetype(str(FONTS / "Anton-Regular.ttf"), size)
            if d.textlength(text, font=f) < pw * 0.9:
                break
            size -= 2
        d.text((x0 + pw / 2, h / 2), text, font=f, fill=ink, anchor="mm")
        d.rectangle([x0, 0, x0 + 3, h], fill=(40, 36, 34))
    im.save(ASSETS / "boards_ads.png")
    return n * AD_W


if __name__ == "__main__":
    main()
    print(f"boards_ads.png {boards_ads():.3f} m")
